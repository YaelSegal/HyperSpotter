import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as distributed
import torch.nn as nn
import wandb
from lightning_fabric.utilities.seed import seed_everything
from prettytable import PrettyTable
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.loggers.logger import DummyLogger
from torch import Tensor
from torch.utils.data.distributed import DistributedSampler
from torchmetrics import Metric
from torchmetrics.functional.classification import binary_roc


def ensure_reproducibility(seed: int) -> None:
    """Ensures reproducibility by setting random seeds and disabling cudnn benchmarking."""
    seed_everything(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def init_loggers(cfg: Dict[str, Any]) -> List[pl_loggers.Logger]:
    """Initializes loggers based on the configuration settings."""
    loggers_list = []
    if cfg.logging.use_log:
        if cfg.logging.logger_name == "wandb":
            if cfg.logging.wandb_id is None:
                resume = "allow"
            else:
                resume = "must"
            dir_to_log = os.path.dirname(os.path.dirname(__file__))
            if cfg.exp_name is None:
                wandb_logger = pl_loggers.WandbLogger(
                    project=cfg.logging.project_name,
                    entity=cfg.logging.entity,
                    id=cfg.logging.wandb_id,
                    resume=resume,
                    settings=wandb.Settings(code_dir=dir_to_log),
                    tags=[cfg.exp_type],
                )
            else:
                wandb_logger = pl_loggers.WandbLogger(
                    project=cfg.logging.project_name,
                    entity=cfg.logging.entity,
                    id=cfg.logging.wandb_id,
                    resume=resume,
                    name=cfg.exp_name,
                    settings=wandb.Settings(code_dir=dir_to_log),
                    tags=[cfg.exp_type],
                )

            loggers_list.append(wandb_logger)

        elif cfg.logging.logger_name == "tensorboard":
            tensorboard_logger = pl_loggers.TensorBoardLogger(name=cfg.exp_name, save_dir="tensorboardKeywords")
            loggers_list.append(tensorboard_logger)
        else:
            logger = DummyLogger()
            loggers_list.append(logger)
    else:
        logger = DummyLogger()
        loggers_list.append(logger)

    return loggers_list


def load_tsv(filename: str) -> List[List[str]]:
    """Loads a TSV file and returns a list of lists."""
    line_list = []
    with open(filename, "r") as f:
        for line in f:
            l = line.strip().split("\t")
            line_list.append(l)

    return line_list


def load_csv(filename: str) -> List[List[str]]:
    """Loads a CSV file and returns a list of lists."""
    line_list = []
    with open(filename, "r") as f:
        for line in f:
            l = line.strip().split(",")
            line_list.append(l)
    return line_list


def list_collate(batch: List[Any]) -> List[Any]:
    """Collates a batch of data, keywords, transcripts, and indices."""
    data, keyword, transcript, idx = list(zip(*batch))

    return [data, keyword, transcript, idx]


def sim_matrix(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Computes the similarity matrix between two sets of vectors a and b.

    Args:
        a (torch.Tensor): The first set of vectors. Shape: (N, D).
        b (torch.Tensor): The second set of vectors. Shape: (M, D).
        eps (float): A small value for numerical stability.

    Returns:
        torch.Tensor: The similarity matrix. Shape: (N, M).
    """
    a_n, b_n = a.norm(dim=1)[:, None], b.norm(dim=1)[:, None]
    a_norm = a / torch.max(a_n, eps * torch.ones_like(a_n))
    b_norm = b / torch.max(b_n, eps * torch.ones_like(b_n))
    sim_mt = torch.mm(a_norm, b_norm.transpose(0, 1))
    return sim_mt


def aiola_sample_negative(
    keywords: List[str],
    transcripts: List[str],
    tokenizer: Any,
    text_encode_func,
    device: str,
    ids: List[int],
    test: bool = False,
) -> Tuple[List[str], torch.Tensor]:
    """
    Samples negative examples as AioLA Paper.

    Args:
        keywords (List[str]): List of keywords.
        transcripts (List[str]): List of transcripts.
        tokenizer (Any): Tokenizer for tokenizing text.
        text_encode_func: Function for encoding text.
        device (str): Device to use for computation.
        ids (List[int]): List of IDs.
        test (bool): Whether to run in test mode.

    Returns:
        Tuple[List[str], torch.Tensor]: Selected keywords array and positive labels tensor.
    """
    total_words_list = []
    for transcript in transcripts:
        transcript_array = transcript.split(" ")
        total_words_list.extend(transcript_array)
    total_words_list = list(set(total_words_list))
    index_list = list(range(len(keywords)))
    pos_example_num = len(keywords) // 2
    pos_index = np.random.choice(index_list, pos_example_num, replace=False)
    is_positive = np.zeros(len(keywords))
    is_positive[pos_index] = 1
    neg_index = np.where(is_positive == 0)[0]
    selected_keywords_array = np.array(keywords)
    selected_keywords_array[neg_index] = ""
    np.random.shuffle(neg_index)
    if test:
        num_index_neg_type = len(pos_index) // 3
        random_neg_index = neg_index[:num_index_neg_type]
        character_sub_neg_index = neg_index[num_index_neg_type : 2 * num_index_neg_type]
        keyword_concat_neg_index = neg_index[2 * num_index_neg_type :]
    else:
        num_index_neg_type = len(pos_index) // 4
        random_neg_index = neg_index[:num_index_neg_type]
        character_sub_neg_index = neg_index[num_index_neg_type : 2 * num_index_neg_type]
        keyword_concat_neg_index = neg_index[2 * num_index_neg_type : 3 * num_index_neg_type]
        nearest_neg_index = neg_index[3 * num_index_neg_type :]

    # select random negative examples
    for i in random_neg_index:
        example_transcript = transcripts[i]
        select_current_neg = False
        while not select_current_neg:
            tmp_neg = random.sample(keywords, 1)[0]
            if tmp_neg in example_transcript:
                continue
            else:
                select_current_neg = True
                selected_keywords_array[i] = tmp_neg

    # create character substitution negative examples
    for i in character_sub_neg_index:
        example_transcript = transcripts[i]
        example_keyword = keywords[i]
        select_current_neg = False
        count = 0
        problem_flag = False
        while not select_current_neg:
            keyword_sub_idx = random.sample(range(len(example_keyword)), 1)[0]
            similar_tokens = tokenizer.get_similar_tokens(example_keyword[keyword_sub_idx])
            if count > len(similar_tokens):
                problem_flag = True
            if similar_tokens == [] or problem_flag:
                new_char = random.sample(tokenizer.vocab.keys(), 1)[0]
                if tokenizer.vocab[new_char] == tokenizer.pad_token_id:
                    continue
            else:
                new_char = random.sample(similar_tokens, 1)[0]
            tmp_neg = example_keyword[:keyword_sub_idx] + new_char[0] + example_keyword[keyword_sub_idx + 1 :]

            if tmp_neg in example_transcript:
                count += 1
                continue
            else:
                select_current_neg = True
                selected_keywords_array[i] = tmp_neg

    # create keyword concatenation. negative examples
    for i in keyword_concat_neg_index:
        example_transcript = transcripts[i]
        example_keyword = keywords[i]
        select_current_neg = False
        while not select_current_neg:
            concat_tmp_neg = random.sample(keywords, 1)[0]
            if random.random() > 0.5:
                tmp_neg = example_keyword + concat_tmp_neg
            else:
                tmp_neg = concat_tmp_neg + example_keyword

            if tmp_neg in example_transcript:
                continue
            else:
                select_current_neg = True
                selected_keywords_array[i] = tmp_neg

    if test:
        return selected_keywords_array, torch.FloatTensor(is_positive).to(device).unsqueeze(1)

    # create nearest neighbor negative examples

    keyword_ids_list = tokenizer(keywords)["input_ids"]
    keyword_lengths = torch.LongTensor([len(item) for item in keyword_ids_list])
    target_transcript_tensor = nn.utils.rnn.pad_sequence(
        [torch.LongTensor(item).to(device) for item in keyword_ids_list],
        padding_value=tokenizer.pad_token_id,
        batch_first=True,
    )

    text_encoding = text_encode_func(target_transcript_tensor, keyword_lengths)
    text_dist = 1 - sim_matrix(text_encoding, text_encoding)
    for i in nearest_neg_index:
        example_transcript = transcripts[i]
        example_keyword = keywords[i]
        current_examples_sorted_dists = torch.argsort(text_dist[i])
        select_current_neg = False
        dist_idx = 0
        while not select_current_neg:
            if dist_idx >= len(current_examples_sorted_dists):
                print("Could not find negative example for nearest neighbor, using random negative example")
                tmp_neg_transcripts_idx = random.sample(range(len(total_words_list)), 1)[0]
                neg_keyword = total_words_list[tmp_neg_transcripts_idx]
            else:
                keywords_idx = current_examples_sorted_dists[dist_idx]
                neg_keyword = keywords[keywords_idx]
            if neg_keyword in example_transcript or neg_keyword == example_keyword:
                dist_idx += 1
                continue
            else:
                select_current_neg = True
                selected_keywords_array[i] = neg_keyword

    return selected_keywords_array, torch.FloatTensor(is_positive).to(device).unsqueeze(1)


def build_mask_by_len(y_lens: torch.Tensor, device: str) -> torch.Tensor:
    """
    Builds a mask tensor based on the lengths of sequences.

    Args:
        y_lens (List[int]): List of sequence lengths.
        device (str): Device to use for computation.

    Returns:
        torch.Tensor: Mask tensor. Shape: (len(y_lens), max_len).
    """
    max_len = max(y_lens)
    mask_tensor = torch.ones(size=(len(y_lens), max_len))
    for idx, target_len in enumerate(y_lens):
        mask_tensor[idx, target_len:] = 0
    return mask_tensor.to(device)


def count_parameters(model, print_total_only: bool = False) -> int:
    """
    Counts the total number of trainable parameters in a model.

    Args:
        model: The model whose parameters are to be counted.
        print_total_only (bool): Whether to print only the total number of parameters.

    Returns:
        int: Total number of trainable parameters.
    """
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        table.add_row([name, params])
        total_params += params
    if not print_total_only:
        print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params


def dim_zero_cat(x: Union[Tensor, List[Tensor]]) -> Tensor:
    """Concatenation along the zero dimension."""
    if isinstance(x, torch.Tensor):
        return x
    x = [y.unsqueeze(0) if y.numel() == 1 and y.ndim == 0 else y for y in x]
    if not x:  # empty list
        raise ValueError("No samples to concatenate")
    return torch.cat(x, dim=0)


class EER(Metric):
    def __init__(self, **kwargs):
        """
        Initializes the Equal Error Rate (EER) metric.

        Args:
            kwargs: Additional arguments.
        """
        super().__init__(**kwargs)
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, preds: Tensor, target: Tensor) -> None:
        """
        Updates the metric with new predictions and targets.

        Args:
            preds (Tensor): Predicted values.
            target (Tensor): Target values.
        """

        self.preds.append(preds)
        self.targets.append(target)

    def compute(self) -> Tensor:
        """
        Computes the EER metric.

        Returns:
            Tensor: The computed EER value.
        """
        preds = dim_zero_cat(self.preds)
        targets = dim_zero_cat(self.targets)
        fprs, tprs, thresholds = binary_roc(preds, targets.int(), thresholds=None)
        fprs, tprs = fprs.cpu().numpy(), tprs.cpu().numpy()
        eer = fprs[np.nanargmin(np.absolute((1 - tprs) - fprs))]

        return torch.tensor(eer).to(preds.device)


class DistributedWeightedSampler(DistributedSampler):
    """Sampler that restricts data loading to a subset of the dataset.
    It is especially useful in conjunction with
    :class:`torch.nn.parallel.DistributedDataParallel`. In such case, each
    process can pass a DistributedSampler instance as a DataLoader sampler,
    and load a subset of the original dataset that is exclusive to it.
    .. note::
        Dataset is assumed to be of constant size.
    Arguments:
        dataset: Dataset used for sampling.
        num_replicas (optional): Number of processes participating in
            distributed training.
        rank (optional): Rank of the current process within num_replicas.
        shuffle (optional): If true (default), sampler will shuffle the indices
    """

    def __init__(self, dataset, num_replicas: Optional[int] = None, rank: Optional[int] = None, shuffle: bool = True):
        if num_replicas is None:
            if not distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = distributed.get_world_size()
        if rank is None:
            if not distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = distributed.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.indices = list(range(len(dataset)))
        labels_list = []
        labels_type = {}
        for idx in self.indices:
            label = self._get_label(idx)

            labels_list.append(label)

            if label in labels_type:
                labels_type[label] += 1
            else:
                labels_type[label] = 1
        weights = [1.0 / labels_type[labels_list[idx]] for idx in self.indices]
        self.weights = torch.DoubleTensor(weights)
        self.total_size = self.num_samples * self.num_replicas
        self.shuffle = shuffle

    def _get_label(self, idx):
        return self.dataset._get_label(idx)

    def __iter__(self):

        torch.manual_seed(self.epoch)
        indices = list((self.indices[i] for i in torch.multinomial(self.weights, self.total_size, replacement=True)))

        # add extra samples to make it evenly divisible
        indices += indices[: (self.total_size - len(indices))]
        assert len(indices) == self.total_size

        # subsample
        indices = indices[self.rank : self.total_size : self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


class ConfigDict(dict):
    def __init__(self, *args, **kwargs):
        super(ConfigDict, self).__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = ConfigDict(value)

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as e:
            raise AttributeError(f"'ConfigDict' object has no attribute '{item}'") from e

    def __setattr__(self, key, value):
        if isinstance(value, dict):
            value = ConfigDict(value)
        self[key] = value

    def __delattr__(self, item):
        try:
            del self[item]
        except KeyError as e:
            raise AttributeError(f"'ConfigDict' object has no attribute '{item}'") from e


def parse_keywords(input_str):
    """
    Parse a string that is either:
    - A comma-separated list of keywords
    - A path to a file containing one keyword per line

    Returns a list of cleaned keywords.
    """
    if os.path.exists(input_str) and os.path.isfile(input_str):
        with open(input_str, "r", encoding="utf-8") as f:
            keywords = [line.strip() for line in f if line.strip()]
    else:
        keywords = [kw.strip() for kw in input_str.split(",") if kw.strip()]

    return keywords
