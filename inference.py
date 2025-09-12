import argparse
from typing import Any, List

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from pytorch_lightning import Trainer
from torch.utils.data import DataLoader

from src.datasets.dataset import InferenceDataset
from src.models import ConformerLightning, WhisperLightning
from src.utils import ConfigDict, parse_keywords


def list_collate(batch: List[Any]) -> List[Any]:
    """Collates a batch of mel_spect, path batch format is dict with 2 keys: 'features' and 'path'."""
    data, path = list(zip(*batch))
    data = list(data)
    path = list(path)
    return data, path


def inference(args):
    device = args.device
    if args.exp_type == "whisper_hyper":
        lightning_module = WhisperLightning
    elif args.exp_type == "conformer_hyper":
        lightning_module = ConformerLightning
    else:
        raise NotImplementedError
    # Load the model
    model = lightning_module.load_from_checkpoint(args.initmodel)
    model = model.to(device)  # Move model to the specified device
    model.eval()  # Set the model to evaluation mode
    features = ConfigDict(
        {
            "features": {
                "stft_hop_length": 0.01,
                "stft_window_length": 0.025,
                "num_filterbank": 80,
                "sample_rate": 16000,
                "n_fft": 400,
            },
            "augmentations": {
                "use_augmentations": False,
            },
        }
    )
    results = []
    with torch.no_grad():
        # Parse keywords
        keywords_list = parse_keywords(args.keywords)
        keyword_ids = model.tokenizer(keywords_list)["input_ids"]
        keyword_lengths = torch.LongTensor([len(item) for item in keyword_ids])
        select_keyword_ids_tensor = nn.utils.rnn.pad_sequence(
            [torch.LongTensor(item).to(device) for item in keyword_ids],
            padding_value=model.tokenizer.pad_token_id,
            batch_first=True,
        )
        keywords_weights = model.get_text_weights(select_keyword_ids_tensor, keyword_lengths)
        # Load the dataset
        dataset = InferenceDataset(args.csv_filename, keywords_list, features)
        dataloader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=list_collate
        )
        for batch in tqdm.tqdm(dataloader):
            x, paths = batch
            # Run inference

            xlens = torch.LongTensor([xi.shape[0] for xi in x]).to(device)
            if max(xlens) != model.cfg.model.max_context:
                max_zeros = torch.zeros((model.cfg.model.max_context, x[0].shape[1])).to(device)
                x.insert(0, max_zeros)
                x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)
                x_tensor = x_tensor[1:, :, :]
            else:
                x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)

            outputs = model.run_classifier(x_tensor, keywords_weights, xlens)
            prob = F.sigmoid(outputs)
            predictions = (prob > args.threshold).cpu().numpy()  # Apply threshold to outputs
            # Process outputs as needed
            for i in range(len(paths)):
                predict_keywords = []
                keyword_prob = []
                for j in range(len(predictions[i])):
                    current_keyword = keywords_list[j]
                    if predictions[i][j] == 1:
                        predict_keywords.append(current_keyword)
                    keyword_prob.append({keywords_list[j]: round(prob[i][j].item(), 3)})
                results.append(
                    {
                        "path": paths[i],
                        "predict_keywords": "|".join(predict_keywords),
                        "keyword_threshold": keyword_prob,
                    }
                )

    # Save results to a CSV file
    results_df = pd.DataFrame(results)
    results_df.to_csv("inference_results.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with a pre-trained model.")
    parser.add_argument(
        "--csv_filename", type=str, required=True, help="Path to a CSV file containing the audio files for inference."
    )
    parser.add_argument(
        "--out_filename", type=str, default="inference_results.csv", help="Path to save the inference results."
    )
    parser.add_argument(
        "--exp_type", type=str, default="conformer_hyper", help="Experiment type: 'whisper_hyper' or 'conformer_hyper'."
    )
    parser.add_argument(
        "--initmodel",
        type=str,
        default="models_checkpoints/hyper_spotter_conformer_4.ckpt",
        help="Path to the pre-trained model checkpoint.",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="batch size for inference.")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for data loading.")
    parser.add_argument(
        "--keywords",
        type=str,
        default="Hi,Bi",
        help="list of keywords separated by commas or path to a file with keywords in each line.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device to run inference on (e.g., 'cuda' or 'cpu').")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for keyword detection.")

    args = parser.parse_args()

    inference(args)
