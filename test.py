import argparse
from pathlib import Path

from inference import InvalidImageError, ModelUnavailableError, predict_image


def main():
    parser = argparse.ArgumentParser(
        description="Show the model's research-only best match among its three tumor categories."
    )
    parser.add_argument("image", help="Path to a PNG or JPEG brain MRI image")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        parser.error(f"Image file does not exist: {image_path}")

    try:
        prediction = predict_image(image_path.read_bytes())
    except InvalidImageError as exc:
        parser.error(str(exc))
    except ModelUnavailableError as exc:
        parser.error(str(exc))

    print(f"Research-only best match: {prediction.label}")
    print("This model cannot determine whether a tumor is present or classify normal scans.")
    print("Do not use this output for diagnosis or treatment decisions.")


if __name__ == "__main__":
    main()