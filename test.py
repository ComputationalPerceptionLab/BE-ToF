"""Evaluate a pretrained BE-ToF model on the released test split."""

import os

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from args import parse_test_args
from dataloader import create_dataset
from network import BEToF, configure_depth_range, configure_evaluation_noise


DEPTH_RESOLUTION = 3
INTENSITY_SCALE = 1000.0
NUM_WORKERS = 2


def save_result_images(gt, prediction, error, scene, step, noise_level, depth_min):
    """Save the scene, ground truth, prediction, and error visualizations."""
    save_dir = f"./test_data_{int(depth_min / 1000 * 3)}_{noise_level}"
    os.makedirs(save_dir, exist_ok=True)

    plt.imsave(os.path.join(save_dir, f"scene_{step}.png"), scene)
    plt.imsave(
        os.path.join(save_dir, f"gt_{step}.png"),
        gt,
        cmap="rainbow",
        vmin=200,
        vmax=800,
    )
    plt.imsave(
        os.path.join(save_dir, f"cal_{step}.png"),
        prediction,
        cmap="rainbow",
        vmin=200,
        vmax=800,
    )
    plt.imsave(
        os.path.join(save_dir, f"error_{step}.png"),
        error,
        cmap="rainbow",
        vmin=0,
        vmax=50,
    )


def main():
    """Run evaluation from command-line arguments."""
    args = parse_test_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    configure_depth_range(args.depth_min)

    test_data = create_dataset(args.dataset_dir, "test")
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )

    model = BEToF(args.model_dir).cuda().eval()
    print(f"Loaded checkpoint: {args.model_dir}")

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    mae_loss = torch.nn.L1Loss()
    mae_sum = 0

    for step, (depth, albedo, ambient, scene) in enumerate(test_loader):
        configure_evaluation_noise(args.noise_level)

        gt_depth = depth.float().cuda()
        gt_albedo = albedo.float().cuda() / INTENSITY_SCALE
        gt_ambient = ambient.float().cuda() / INTENSITY_SCALE

        with torch.no_grad():
            output, *_ = model(gt_depth, gt_albedo, gt_ambient)

        mae = DEPTH_RESOLUTION * mae_loss(
            output.reshape_as(gt_depth),
            gt_depth.float().clone(),
        )
        mae_sum += mae

        depth_gt_viz = gt_depth[0, 0].cpu().numpy()
        depth_cal_viz = output[0, 0].detach().cpu().numpy()
        error_viz = torch.abs(gt_depth[0, 0] - output[0, 0]).detach().cpu().numpy()
        scene_viz = scene[0].permute(1, 2, 0).numpy()
        save_result_images(
            depth_gt_viz,
            depth_cal_viz,
            error_viz,
            scene_viz,
            step,
            args.noise_level,
            args.depth_min,
        )

    average_mae = mae_sum / (step + 1)
    print("Average MAE:", average_mae.item())


if __name__ == "__main__":
    main()
 
