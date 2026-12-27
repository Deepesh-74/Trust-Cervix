"""Train the cervical cytology classifier from data/labels.csv.

Usage (from the repository root):
    python -m backend.train
    python -m backend.train --epochs 20 --fine-tune-epochs 10 --output models/cervical_model.h5

Writes the model, its class-name sidecar and test metrics to the output path.
The API loads models/cervical_model.h5 automatically on next start.
"""

from __future__ import annotations

import argparse
import logging

from backend.model import DEFAULT_MODEL_PATH, train_model
from backend.utils import IMG_SIZE, prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", default="data/labels.csv")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE[0])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    img_size = (args.img_size, args.img_size)
    train_ds, val_ds, test_ds, classes = prepare_dataset(
        args.labels, args.images, img_size=img_size, batch_size=args.batch_size
    )
    print(f"Classes: {classes}")
    train_model(
        train_ds,
        val_ds,
        test_ds,
        args.output,
        num_classes=len(classes),
        class_names=classes,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        pretrained=not args.no_pretrained,
        img_size=img_size,
    )


if __name__ == "__main__":
    main()
