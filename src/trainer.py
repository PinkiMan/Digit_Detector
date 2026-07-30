__author__ = "Pinkas Matěj"
__maintainer__ = "Pinkas Matěj"
__email__ = "pinkas.matej@gmail.com"
__created__ = "28/07/2026"
__date__ = "28/07/2026"
__status__ = "Prototype"
__version__ = "0.1.0"
__copyright__ = ""
__license__ = ""
__credits__ = []

"""
Project: Digit_Detector
Filename: trainer.py
Directory: src/
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import wandb
from pathlib import Path
from tqdm import tqdm


class PytorchTrainer:
    """Class managing the complete training lifecycle of the PyTorch model."""
    def __init__(self, model: nn.Module, config: dict, train_loader: DataLoader, val_loader: DataLoader):
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader

        # setup paths
        self.project_root = Path(__file__).resolve().parent.parent
        self.checkpoint_dir = self.project_root / config['directory']['checkpoint_dir']
        self.model_path = self.project_root / config['directory']['model_path']
        self.tensorboard_dir = self.project_root / config['directory']['tensorboard_dir']
        self.wandb_dir = self.project_root / config['directory']['wandb_dir']

        # create directories
        for path in [self.checkpoint_dir, self.model_path.parent, self.tensorboard_dir, self.wandb_dir]:
            path.mkdir(parents=True, exist_ok=True)

        # setup device and model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        print(f"[*] Training initialized on device: {self.device}")

        # setup optimization
        params = config['train_parameters']
        self.epochs = params['epochs']
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay']
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=params['lr_drop_factor'], patience=params['lr_drop_patience']
        )

        # setup logging tools
        wandb.init(project="digit-detector", config=self.config, dir=str(self.wandb_dir))
        self.tb_writer = SummaryWriter(log_dir=str(self.tensorboard_dir))

        self.start_epoch = 1
        self.best_val_loss = float('inf')

        if config['model_parameters']['load_model']:
            self.load_checkpoint()

    def save_checkpoint(self, epoch: int, is_best: bool) -> None:
        """Saves the current model and optimizer state."""

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss
        }
        filename = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, filename)
        if is_best:
            torch.save(self.model.state_dict(), self.model_path)

    def load_checkpoint(self) -> None:
        """Loads the latest checkpoint to resume training."""

        checkpoints = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        if not checkpoints:
            print("[!] No checkpoint found. Starting from scratch.")
            return

        latest_ckpt = max(checkpoints, key=os.path.getmtime)
        checkpoint = torch.load(latest_ckpt, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint['best_val_loss']

        print(f"[*] Resumed from checkpoint: {latest_ckpt.name}")

    def run(self) -> None:
        """Main training and validation loop."""

        print("\n[*] Starting training loop...", flush=True)

        for epoch in range(self.start_epoch, self.epochs + 1):
            self._train_epoch(epoch)    # 1. Training step

            val_loss, val_acc = self._validate_epoch(epoch) # 2. Validation step

            self.scheduler.step(val_loss)   # 3. adjust learning rate based on validation loss

            # save model if validation loss improves
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            self.save_checkpoint(epoch, is_best)

            tqdm.write(f"Epoch {epoch:02d}/{self.epochs} | Val Acc: {val_acc:5.2f}% | Val Loss: {val_loss:.4f}")

        self.tb_writer.close()
        wandb.finish()
        print("[*] Training successfully completed!")

    def _train_epoch(self, epoch: int) -> None:
        self.model.train()

        pbar = tqdm(self.train_loader, desc=f"Train E{epoch:02d}", leave=False, file=sys.stdout)

        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            # logging
            if batch_idx % 100 == 0:
                step = (epoch - 1) * len(self.train_loader) + batch_idx
                self.tb_writer.add_scalar('Train/Loss', loss.item(), step)
                wandb.log({"train/batch_loss": loss.item(), "step": step})

            # update progress bar
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

    def _validate_epoch(self, epoch: int) -> tuple[float, float]:
        self.model.eval()
        val_loss, correct, total = 0.0, 0, 0

        pbar = tqdm(self.val_loader, desc=f"Val   E{epoch:02d}", leave=False, file=sys.stdout)

        with torch.no_grad():
            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)

                val_loss += self.criterion(output, target).item()
                predicted = output.argmax(dim=1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        val_loss /= len(self.val_loader)
        val_acc = 100. * correct / total

        # logging
        self.tb_writer.add_scalar('Val/Loss', val_loss, epoch)
        self.tb_writer.add_scalar('Val/Accuracy', val_acc, epoch)
        wandb.log({"val/loss": val_loss, "val/accuracy": val_acc, "epoch": epoch})

        return val_loss, val_acc

if __name__ == '__main__':
    pass
