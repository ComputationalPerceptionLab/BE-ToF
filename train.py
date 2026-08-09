"""Train and validate the BE-ToF model."""

import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from args import parse_train_args
from dataloader import create_dataset
from loss_function import DoubleWellLoss, FirstOrderDifferenceLoss, fisher_loss
from network import BEToF, configure_depth_range, configure_training_noise


DEFAULT_SEED = 3
DEPTH_RESOLUTION = 3
INTENSITY_SCALE = 1000.0
NUM_WORKERS = 2


def set_random_seed(seed):
    """Configure deterministic random-number generation for training."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_loader(dataset_root, split, batch_size):
    """Create a shuffled DataLoader using the release-compatible settings."""
    return DataLoader(
        create_dataset(dataset_root, split),
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )


def create_result_figure(gt, prediction, error, scene):
    """Create the four-panel validation visualization."""
    fig = plt.figure(figsize=(16, 4))

    ax = plt.subplot(1, 4, 1)
    ax.imshow(scene)
    ax.set_title("Scene")

    ax = plt.subplot(1, 4, 2)
    ax.imshow(gt, cmap="rainbow", vmin=200, vmax=800)
    ax.set_title("GT")

    ax = plt.subplot(1, 4, 3)
    ax.imshow(prediction, cmap="rainbow", vmin=200, vmax=800)
    ax.set_title("Prediction")

    ax = plt.subplot(1, 4, 4)
    ax.imshow(error, cmap="rainbow", vmin=0, vmax=50)
    ax.set_title("Error")

    fig.tight_layout()
    plt.close()
    return fig


def save_demodulation_plot(result_dir, d0, d1, d2, d3, c0, c1, c2, c3, epoch, step):
    """Save learned demodulation functions and correlations."""
    values = [
        tensor.cpu().detach().numpy() for tensor in (d0, d1, d2, d3, c0, c1, c2, c3)
    ]
    titles = ["D0", "D1", "D2", "D3", "C0", "C1", "C2", "C3"]

    fig = plt.figure(figsize=(16, 8))
    for index, (value, title) in enumerate(zip(values, titles), start=1):
        ax = plt.subplot(2, 4, index)
        ax.plot(value)
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, "demod", f"{epoch}_{step}.png"))
    plt.close()


def validate(model, validate_loader, epoch, train_steps, args, mse_loss):
    """Evaluate the model and return the average release-compatible scaled MSE."""
    scaled_mse_sum = 0
    model.eval()

    for step, (depth, albedo, ambient, scene) in enumerate(validate_loader):
        total_steps = epoch * train_steps + step
        configure_training_noise(epoch, step, train_steps)

        gt_depth = depth.float().cuda()
        gt_albedo = albedo.float().cuda() / INTENSITY_SCALE
        gt_ambient = ambient.float().cuda() / INTENSITY_SCALE

        with torch.no_grad():
            output, *_ = model(gt_depth, gt_albedo, gt_ambient)

        scaled_mse = DEPTH_RESOLUTION * mse_loss(
            output.reshape_as(gt_depth),
            gt_depth.float().clone(),
        )
        scaled_mse_sum += scaled_mse

        if step % 20 == 0:
            depth_gt_viz = gt_depth[0, 0].cpu().numpy()
            depth_cal_viz = output[0, 0].detach().cpu().numpy()
            error_viz = torch.abs(gt_depth[0, 0] - output[0, 0]).detach().cpu().numpy()
            scene_viz = scene[0].permute(1, 2, 0).numpy()
            figure = create_result_figure(
                depth_gt_viz, depth_cal_viz, error_viz, scene_viz
            )
            figure.savefig(
                os.path.join(args.result_dir, "validate", f"{total_steps}.png")
            )

    average_scaled_mse = scaled_mse_sum / (step + 1)
    print(
        f"\033[1;33mValidation result at epoch {epoch}: "
        f"scaled MSE = {average_scaled_mse:.4f}\033[0m"
    )
    return average_scaled_mse


def main():
    """Run training from command-line arguments."""
    args = parse_train_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    seed = DEFAULT_SEED if args.seed is None else args.seed
    set_random_seed(seed)

    configure_depth_range(args.depth_min)

    train_loader = create_loader(args.dataset_dir, "train", args.batch_size)
    validate_loader = create_loader(args.dataset_dir, "validate", args.batch_size)

    if args.load_model:
        model = BEToF(args.model_dir).cuda()
        print(f"Loaded checkpoint: {args.model_dir}")
    else:
        model = BEToF().cuda()

    mse_loss = torch.nn.MSELoss()
    double_well_loss = DoubleWellLoss()
    first_difference_loss = FirstOrderDifferenceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=10, gamma=0.7, last_epoch=-1
    )

    os.makedirs(os.path.join(args.result_dir, "demod"), exist_ok=True)
    os.makedirs(os.path.join(args.result_dir, "validate"), exist_ok=True)
    depth_start_m = args.depth_min * DEPTH_RESOLUTION // 1000
    checkpoint_name = f"betof_{depth_start_m}_{depth_start_m + 3}m_best.pth"
    best_scaled_mse = float("inf")

    for epoch in range(args.epoch):
        model.train()
        epoch_timestamp = time.time()

        for step, (depth, albedo, ambient, _) in enumerate(train_loader):
            step_timestamp = time.time()
            total_steps = epoch * len(train_loader) + step
            configure_training_noise(epoch, step, len(train_loader))

            gt_depth = depth.float().cuda()
            gt_albedo = albedo.float().cuda() / INTENSITY_SCALE
            gt_ambient = ambient.float().cuda() / INTENSITY_SCALE

            output, learned, _, d0, d1, d2, d3, c0, c1, c2, c3 = model(
                gt_depth, gt_albedo, gt_ambient
            )
            reconstruction_loss = mse_loss(
                output.reshape_as(gt_depth),
                gt_depth.float().clone(),
            )
            information_loss = -fisher_loss(learned)
            regularization_loss = double_well_loss(d0, d1, d2, d3)
            smoothness_loss = first_difference_loss(d0, d1, d2, d3)

            if epoch < 40:
                loss = (
                    reconstruction_loss
                    + 5e-4 * information_loss
                    + 5e-2 * regularization_loss
                    + 5 * smoothness_loss
                )
            else:
                loss = (
                    reconstruction_loss
                    + 5e-5 * information_loss
                    + regularization_loss
                    + 5 * smoothness_loss
                )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print(
                "epoch %d, step %d, time = %.4fs, loss = %.4f"
                % (epoch, step, time.time() - step_timestamp, loss.item())
            )

            if total_steps % 100 == 0:
                save_demodulation_plot(
                    args.result_dir,
                    d0,
                    d1,
                    d2,
                    d3,
                    c0,
                    c1,
                    c2,
                    c3,
                    epoch,
                    step,
                )

        scheduler.step()
        average_scaled_mse = validate(
            model,
            validate_loader,
            epoch,
            len(train_loader),
            args,
            mse_loss,
        )

        if average_scaled_mse < best_scaled_mse:
            best_scaled_mse = average_scaled_mse
            torch.save(
                model.state_dict(),
                os.path.join(args.result_dir, checkpoint_name),
            )

        elapsed_minutes = (time.time() - epoch_timestamp) / 60
        print(
            f"\033[1;32mEpoch {epoch} full training time = "
            f"{elapsed_minutes:.4f} minutes\033[0m"
        )


if __name__ == "__main__":
    main()
 
