from torch.utils.tensorboard import SummaryWriter
import torch
import argparse
import os
import glob
import time
from model import APAN


def find_latest_checkpoint(models_dir="models"):
	paths = glob.glob(os.path.join(models_dir, "*.pth"))
	if not paths:
		return None
	return max(paths, key=os.path.getmtime)


def extract_state_dict(checkpoint):
	# checkpoint can be a state_dict or a dict with keys like 'state_dict' or 'model'
	if not isinstance(checkpoint, dict):
		return checkpoint
	# common keys
	for k in ("state_dict", "model", "net", "state"):
		if k in checkpoint:
			return checkpoint[k]
	# Otherwise assume it's already a state dict
	return checkpoint


def infer_header_shapes(state_dict):
	# Try to infer num_classes and num_attributes from classifier weights
	num_classes = None
	num_attributes = None
	for k, v in state_dict.items():
		key = k
		# strip possible 'module.' prefix
		if key.startswith("module."):
			key = key[len("module."):]
		# match attr_classifier first to avoid suffix overlap
		if key.endswith("attr_classifier.weight"):
			num_attributes = v.shape[0]
		elif key.endswith("classifier.weight"):
			# ensure we didn't accidentally match attr above
			if not key.endswith("attr_classifier.weight"):
				num_classes = v.shape[0]
	return num_classes, num_attributes


def print_param_summary(model):
	total = 0
	trainable = 0
	print("Layer parameter summary:")
	for name, p in model.named_parameters():
		n = p.numel()
		total += n
		if p.requires_grad:
			trainable += n
		print(f"  {name}: {tuple(p.shape)} ({n} params){' [trainable]' if p.requires_grad else ''}")
	print(f"Total params: {total:,}")
	print(f"Trainable params: {trainable:,}")


def main():
	parser = argparse.ArgumentParser(description="Visualize saved APAN model in TensorBoard and print layer summary")
	parser.add_argument("--weights", type=str, default=None, help="Path to .pth weights file. If omitted, picks latest in models/.")
	parser.add_argument("--logdir", type=str, default=None, help="TensorBoard logdir. Defaults to runs/visualize_model_<timestamp>")
	parser.add_argument("--img_h", type=int, default=256, help="Input image height")
	parser.add_argument("--img_w", type=int, default=128, help="Input image width")
	args = parser.parse_args()

	weights_path = args.weights or find_latest_checkpoint("models")
	print(f"Loading checkpoint: {weights_path}")
	ckpt = torch.load(weights_path, map_location="cpu")
	state_dict = extract_state_dict(ckpt)

	num_classes, num_attributes = infer_header_shapes(state_dict)
	# Fallbacks used in model.py example
	if num_classes is None:
		num_classes = 751
	if num_attributes is None:
		num_attributes = 10

	model = APAN(num_classes=num_classes, num_attributes=num_attributes, weights=None)

	# Try to normalize keys (handle 'module.' prefix)
	sd = {}
	for k, v in state_dict.items():
		newk = k
		if k.startswith("module."):
			newk = k[len("module."):]
		sd[newk] = v

	load_res = model.load_state_dict(sd, strict=False)
	print("Load state dict result:", load_res)

	# Print parameter summary
	print_param_summary(model)

	# TensorBoard writer
	t = int(time.time())
	logdir = args.logdir or os.path.join("runs", f"visualize_model_{t}")
	writer = SummaryWriter(log_dir=logdir)

	# Dummy input matching the model's expected size
	dummy_input = torch.randn(1, 3, args.img_h, args.img_w)

	model.eval()
	try:
		writer.add_graph(model, dummy_input)
		print(f"TensorBoard graph written to {logdir}")
	except Exception as e:
		print("Failed to add graph to TensorBoard:", e)
		print("You can still open the weights and inspect parameters manually.")

	writer.close()


if __name__ == "__main__":
	main()
