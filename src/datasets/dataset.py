import random
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import torch
import torchaudio
from pytorch_lightning.core import LightningDataModule

from src.processing import features_factory
from src.processing.normalizer import normalizer_factory
from src.utils import DistributedWeightedSampler, list_collate, load_csv, load_tsv


class KeywordDataset(torch.utils.data.Dataset):

    def __init__(self, file_path: str, cfg: Dict[str, Any], eval: bool = False):
        """
        Args:
            file_path (str): Path to the dataset file.
            cfg (Dict[str, Any]): Configuration settings.
            eval (bool): Flag indicating if the model is in evaluation mode.
        """
        super().__init__()
        self.file_path = file_path
        self.max_phrase_length = cfg.max_phrase_length
        self.features_extractor = features_factory(cfg, eval=eval)
        self.eval = eval
        dataset = load_tsv(file_path)
        self.dataset = dataset[1:]
        self.headers = dataset[0]
        # self.use_file_keywords = cfg.dataset.use_file_keywords# TODO-check if this is needed
        print(f"Loaded {len(self.dataset)} samples from {file_path}")
        if cfg.normalizer != "":
            self.normalizer = normalizer_factory(cfg.normalizer.name)
        else:
            self.normalizer = None

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, str, str]:
        """
        Args:
            idx (int): Index of the item in the dataset.

        Returns:
            Tuple[torch.Tensor, str, str, str]: Features, keyword, transcript, wav_path.
        """
        item = self.dataset[idx]
        if len(item) == 3:
            wav_path, normalized_text, duration = item
        elif len(item) == 4:
            wav_path, keyword2use, normalized_text, real_target = item
            if float(real_target) == 0:
                normalized_text = keyword2use + "_not"
            else:
                normalized_text = keyword2use
        else:
            id, wav_path, raw_text, normalized_text, speaker_id, split, gender, is_gold_transcript, accent = item

        if self.normalizer is not None:
            normalized_text = self.normalizer(normalized_text).strip()
        all_words = normalized_text.split(" ")
        if normalized_text == "":
            raise ValueError(
                "Keyword is empty,idx: ", idx, "wav_path: ", wav_path, "normalized_text: ", normalized_text
            )
        if self.eval:
            keyword = keyword2use
        else:
            phrase_len = random.randint(
                1, min(self.max_phrase_length, len(all_words))
            )  # select the number of the words in the keyword
            keyword_start_idx = random.randint(0, len(all_words) - phrase_len)
            keyword = " ".join(all_words[keyword_start_idx : keyword_start_idx + phrase_len])

        y, sr = torchaudio.load(wav_path)
        if y.shape[1] / sr > 30:  # HACK if longer than 30 seconds take the first 30 seconds
            y = y[:, : sr * 30]
        features = self.features_extractor(y, sr)
        transcript = normalized_text
        return features, keyword, transcript, wav_path


class LibriPhraseDataset(torch.utils.data.Dataset):

    def __init__(self, file_path: str, cfg: Dict[str, Any], eval: bool = False):
        """
        Args:
            file_path (str): Path to the dataset file.
            cfg (Dict[str, Any]): Configuration settings.
            eval (bool): Flag indicating if the model is in evaluation mode.
        """
        super().__init__()
        self.file_path = file_path
        self.max_phrase_length = cfg.max_phrase_length
        self.features_extractor = features_factory(cfg, eval=eval)
        dataset = load_csv(file_path)
        dataset_pd = pd.DataFrame(dataset[1:], columns=dataset[0])
        if cfg.dataset.type == "diffspk_easyneg":
            dataset_pd = dataset_pd[dataset_pd["type"] != "diffspk_hardneg"]
        elif cfg.dataset.type == "diffspk_hardneg":
            dataset_pd = dataset_pd[dataset_pd["type"] != "diffspk_easyneg"]
        elif cfg.dataset.type == "all":
            dataset_pd = dataset_pd
        else:
            raise ValueError("Unknown dataset type: ", cfg.dataset.type)

        dataset_pd["text_len"] = dataset_pd.anchor_text.str.split().apply(len)
        self.dataset = dataset_pd

        self.headers = dataset[0]
        print(f"Loaded {len(self.dataset)} samples from {file_path}")
        if cfg.normalizer != "":
            self.normalizer = normalizer_factory(cfg.normalizer.name)
        else:
            self.normalizer = None

    def __len__(self):
        return len(self.dataset)

    def _get_label(self, idx: int) -> int:
        row = self.dataset.iloc[idx]
        return row.text_len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, str, int]:
        """
        Args:
            idx (int): Index of the item in the dataset.

        Returns:
            Tuple[torch.Tensor, str, str, int]: Features, keyword, transcript, index.
        """
        row = self.dataset.iloc[idx]
        normalized_text = row.anchor_text
        if self.normalizer is not None:
            normalized_text = self.normalizer(normalized_text).strip()

        keyword = row.comparison_text
        if self.normalizer is not None:
            keyword = self.normalizer(keyword).strip()

        y, sr = torchaudio.load(row.anchor)

        if y.shape[1] / sr > 30:  # HACK if longer than 30 seconds take the first 30 seconds
            y = y[:, : sr * 30]
        features = self.features_extractor(y, sr)
        transcript = normalized_text
        return features, keyword, transcript, idx


class KeywordsLightningData(LightningDataModule):

    def __init__(self, cfg: Dict[str, Any]):
        """
        Args:
            cfg (Dict[str, Any]): Configuration settings.
        """
        super().__init__()
        self.cfg = cfg
        self.collate_fn = list_collate

    def setup(self, stage: Optional[str] = None):
        cfg = self.cfg
        # Assign train/val datasets for use in dataloaders
        dataset_type = LibriPhraseDataset if cfg.dataset.name == "libriphrase" else KeywordDataset
        if stage == "fit" or stage is None:
            print("Loading train dataset")
            self.train_dataset = dataset_type(cfg.dataset.train_file_path, cfg)

            print("Loading val dataset")
            self.val_dataset = dataset_type(cfg.dataset.val_file_path, cfg, eval=True)

        # Assign test dataset for use in dataloader(s)
        print(f"filename: {cfg.dataset.test_file_path}")
        if stage == "test" or stage is None:
            if cfg.dataset.name == "libriphrase" and cfg.dataset.type == "all":
                self.test_dataset = []
                cfg.dataset.type = "diffspk_easyneg"
                self.test_dataset.append(dataset_type(cfg.dataset.test_file_path, cfg, eval=True))
                cfg.dataset.type = "diffspk_hardneg"
                self.test_dataset.append(dataset_type(cfg.dataset.test_file_path, cfg, eval=True))
                cfg.dataset.type = "all"
            else:
                self.test_dataset = dataset_type(cfg.dataset.test_file_path, cfg, eval=True)

    def train_dataloader(self):
        train_dataset = self.train_dataset

        if self.cfg.sampler.name == "weighted":
            sampler = DistributedWeightedSampler(train_dataset, shuffle=True)
        elif self.cfg.sampler.name == "random":
            sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
        else:
            raise ValueError("Unknown sampler: ", self.cfg.sampler.name)

        shuffle = False
        num_workers = self.cfg.num_workers
        dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn,
            num_workers=num_workers,
            pin_memory=True,
            sampler=sampler,
        )
        return dataloader

    def create_val_loader(self, dataset):

        shuffle = False
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=False)

        num_workers = self.cfg.num_workers
        val_dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn,
            num_workers=num_workers,
            pin_memory=True,
            sampler=sampler,
        )
        return val_dataloader

    def val_dataloader(self):
        # option to more than 1 val dataloader
        loaders_list = []
        val_dataset = self.val_dataset
        dataloader_val = self.create_val_loader(val_dataset)
        loaders_list.append(dataloader_val)

        return loaders_list

    def create_dataloader(self, dataset):
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=False)
        num_workers = self.cfg.num_workers
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
            num_workers=num_workers,
            pin_memory=True,
            sampler=sampler,
        )
        return dataloader

    def test_dataloader(self):

        if self.cfg.dataset.name == "libriphrase" and self.cfg.dataset.type == "all":
            loaders_list = []
            for dataset in self.test_dataset:
                dataloader = self.create_dataloader(dataset)
                loaders_list.append(dataloader)
            return loaders_list
        else:
            return self.create_dataloader(self.test_dataset)


class InferenceDataset(torch.utils.data.Dataset):
    def __init__(self, file_path: str, keywords_list, cfg: Dict[str, Any]):
        """
        Args:
            file_path (str): Path to the dataset file.
            cfg (Dict[str, Any]): Configuration settings.
        """
        super().__init__()
        self.file_path = file_path
        self.features_extractor = features_factory(cfg, eval=True)
        dataset = pd.read_csv(file_path)
        self.dataset = pd.DataFrame(
            [{**row, "keyword": keyword} for _, row in dataset.iterrows() for keyword in keywords_list]
        ).to_dict(orient="records")
        self.dataset = dataset.to_dict(orient="records")

        print(f"Loaded {len(self.dataset)} samples from {file_path}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        row = self.dataset[idx]
        wav_path = row["audio_path"]
        # keyword = row["keyword"]
        y, sr = torchaudio.load(wav_path)
        features = self.features_extractor(y, sr)
        return features, wav_path
