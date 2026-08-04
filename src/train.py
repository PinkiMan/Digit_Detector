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
Filename: train.py
Directory: src/
"""

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import MNISTConvNet
from trainer import PytorchTrainer



config = {
    'train_parameters': {
        'learning_rate': 0.001,
        'epochs': 15,
        'batch_size': 128,
        'weight_decay': 1e-4,
        'lr_drop_factor': 0.5,
        'lr_drop_patience': 2,
    },
    'directory': {
        'dataset_dir': 'data/dataset',
        'model_path': 'data/model/mnist_cnn.pth',
        'checkpoint_dir': 'data/model/checkpoints',
        'tensorboard_dir': 'data/runs',
        'wandb_dir': 'data/wandb'
    },
    'model_parameters': {
        'load_model': False
    }
}


def main():
    project_root = Path(__file__).resolve().parent.parent

    # dataset directory
    dataset_dir = project_root / config['directory']['dataset_dir']
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # data augmentation
    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.1, 1.2)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # download and load datasets
    train_dataset = datasets.MNIST(str(dataset_dir), train=True, download=True, transform=train_transform)
    val_dataset = datasets.MNIST(str(dataset_dir), train=False, download=True, transform=val_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=config['train_parameters']['batch_size'],
        shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config['train_parameters']['batch_size'],
        shuffle=False, num_workers=4
    )

    # initialize model and trainer
    model = MNISTConvNet()
    trainer = PytorchTrainer(model, config, train_loader, val_loader)
    trainer.run()


if __name__ == "__main__":
    main()
