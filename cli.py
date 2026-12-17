import argparse
import sys
import os

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model_trainer import train_and_evaluate_all, predict_message, load_trained_pipeline

def main():
    parser = argparse.ArgumentParser(description="Spam Message Detector CLI Tool")
    subparsers = parser.add_subparsers(dest="command", help="Sub-command to execute")

    # Command: train
    train_parser = subparsers.add_parser("train", help="Train and benchmark all spam detection models")
    train_parser.add_argument("--data", type=str, default=None, help="Path to custom CSV dataset")

    # Command: predict
    predict_parser = subparsers.add_parser("predict", help="Predict if a message is Spam or Ham")
    predict_parser.add_argument("--message", "-m", type=str, required=True, help="Text message to classify")

    # Command: demo
    subparsers.add_parser("demo", help="Run automated test predictions on sample messages")

    args = parser.parse_args()

    if args.command == "train":
        print("[CLI] Starting model training and benchmarking...")
        train_and_evaluate_all(data_path=args.data)
        print("[CLI] Training complete!")

    elif args.command == "predict":
        pipeline = load_trained_pipeline()
        if pipeline is None:
            print("[CLI] No trained model found. Running training first...")
            pipeline, _, _ = train_and_evaluate_all()

        label, prob, conf = predict_message(args.message, pipeline=pipeline)
        print("\n--- PREDICTION RESULT ---")
        print(f"Input Message  : {args.message}")
        print(f"Classification : {label}")
        print(f"Spam Probability: {prob:.4f}")
        print(f"Confidence     : {conf * 100:.2f}%\n")

    elif args.command == "demo":
        pipeline = load_trained_pipeline()
        if pipeline is None:
            print("[CLI] Training models first for demo...")
            pipeline, _, _ = train_and_evaluate_all()

        test_messages = [
            "CONGRATULATIONS! You have won $1000 cash prize. Call 0800-123-4567 immediately to claim.",
            "Hey mom, I'll be home for dinner around 7pm. Love you!",
            "URGENT: Your bank account access has been limited. Click http://secure-bank-login.com to restore access.",
            "Are we still on for our meeting tomorrow at 10 AM?",
            "Get 50% OFF your next order! Use promo code SPAM50 at checkout. Click http://bit.ly/deal"
        ]

        print("\n================ DEMO PREDICTIONS ================")
        for msg in test_messages:
            label, prob, conf = predict_message(msg, pipeline=pipeline)
            print(f"[{label:<16}] (Spam Prob: {prob:.2f}) -> \"{msg}\"")
        print("==================================================\n")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
