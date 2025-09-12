import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf, open_dict
from torch import optim
from torchmetrics import AUROC, F1Score, MeanMetric
from torchmetrics.text import WordErrorRate

# from models.modules import models_factory
from src.models.modules import models_factory
from src.processing.tokenizer import tokenizer_factory
from src.utils import utils


class WhisperLightning(pl.LightningModule):
    def __init__(self, cfg):
        super(WhisperLightning, self).__init__()

        self.cfg = cfg

        self.model = models_factory(cfg.model)
        self.model.freeze(params=cfg.model)

        self.train_loss_tracker = MeanMetric()
        self.val_loss_tracker = MeanMetric()
        self.val_auc = AUROC(task="binary")
        self.val_f1 = F1Score(task="binary")
        self.val_eer = utils.EER()

        self.tokenizer = tokenizer_factory(cfg.tokenizer)

        if cfg.loss == "bce":
            self.loss = nn.BCEWithLogitsLoss(reduction="none")
        else:
            raise NotImplementedError("Only bce loss is supported for now")
        self.save_hyperparameters(cfg)
        self.prev_loader = -1
        self.keyword_data = []

    def update_hyperparams(self, cfg, save=False):

        self.cfg = cfg
        if save:
            self._set_hparams(cfg)
            self.model.freeze(params=cfg.model)

    def forward(self, x, xlens):
        # in lightning, forward defines the prediction/inference actions
        logits = self.model(x, xlens)
        return logits

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop. It is independent of forward

        device = self.device

        x, keyword, transcript, ids = batch

        xlens = torch.LongTensor([xi.shape[0] for xi in x]).to(device)
        if max(xlens) != self.cfg.model.max_context:
            max_zeros = torch.zeros((self.cfg.model.max_context, x[0].shape[1])).to(device)
            x.insert(0, max_zeros)
            x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)
            x_tensor = x_tensor[1:, :, :]
        else:
            x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)

        if self.cfg.dataset.name == "libriphrase":
            selected_keywords = keyword
            targets = (
                torch.tensor([key == trn for key, trn in zip(keyword, transcript)]).float().to(device).unsqueeze(1)
            )
        else:
            selected_keywords, targets = utils.aiola_sample_negative(
                keyword, transcript, self.tokenizer, self.model.encode_text, device, ids
            )
        selected_keyword_ids_list = self.tokenizer(selected_keywords)["input_ids"]
        selected_keyword_lengths = torch.LongTensor([len(item) for item in selected_keywords])
        select_keyword_ids_tensor = nn.utils.rnn.pad_sequence(
            [torch.LongTensor(item).to(device) for item in selected_keyword_ids_list],
            padding_value=self.tokenizer.pad_token_id,
            batch_first=True,
        )
        logits = self.model(x_tensor, xlens, select_keyword_ids_tensor, selected_keyword_lengths)

        loss = self.loss(logits, targets)
        self.train_loss_tracker(loss)
        self.log("train/loss", self.train_loss_tracker, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        return loss.mean()

    def on_train_epoch_end(self):
        # log epoch metric
        self.train_loss_tracker.reset()
        self.reset_val_matrics()

    def validation_step(self, batch, batch_idx):
        return self.eval_step(batch, batch_idx, "val")

    def reset_val_matrics(self):
        self.val_loss_tracker.reset()
        self.val_f1.reset()
        self.val_auc.reset()
        self.val_eer.reset()

    def test_step(self, batch, batch_idx, dataloader_idx=None):
        if self.prev_loader != dataloader_idx:
            self.reset_val_matrics()
            self.prev_loader = dataloader_idx
        return self.eval_step(batch, batch_idx, "test", dataloader_idx)

    def eval_step(self, batch, batch_idx, step_type, dataloader_idx=None):
        device = self.device

        x, selected_keywords, transcript, ids = batch

        xlens = torch.LongTensor([xi.shape[0] for xi in x]).to(device)
        if max(xlens) != self.cfg.model.max_context:
            max_zeros = torch.zeros((self.cfg.model.max_context, x[0].shape[1])).to(device)
            x.insert(0, max_zeros)
            x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)
            x_tensor = x_tensor[1:, :, :]
        else:
            x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)

        targets = (
            torch.tensor([key == trn for key, trn in zip(selected_keywords, transcript)])
            .float()
            .to(device)
            .unsqueeze(1)
        )
        selected_keyword_ids_list = self.tokenizer(selected_keywords)["input_ids"]
        selected_keyword_lengths = torch.LongTensor([len(item) for item in selected_keywords])
        select_keyword_ids_tensor = nn.utils.rnn.pad_sequence(
            [torch.LongTensor(item).to(device) for item in selected_keyword_ids_list],
            padding_value=self.tokenizer.pad_token_id,
            batch_first=True,
        )
        logits = self.model(x_tensor, xlens, select_keyword_ids_tensor, selected_keyword_lengths)

        loss = self.loss(logits, targets)

        if torch.isnan(loss).any() or torch.isinf(loss).any():
            print(ids)
            raise ValueError("eval Loss is nan")

        self.val_loss_tracker(loss)

        f1 = self.val_f1(logits, targets)
        auc = self.val_auc(logits, targets)
        val_eer = self.val_eer(F.sigmoid(logits), targets)

        self.log(
            f"{step_type}/loss", self.val_loss_tracker, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True
        )
        self.log(f"{step_type}/auc", self.val_auc, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log(f"{step_type}/f1", self.val_f1, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log(f"{step_type}/eer", self.val_eer, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        self.keyword_data.extend(list(zip(ids, selected_keywords, transcript, targets.squeeze(1).cpu().numpy())))

    def on_validation_start(self):
        self.on_eval_start("val")

    def on_test_start(self):
        self.on_eval_start("test")

    def on_eval_start(self, step_type):
        utils.ensure_reproducibility(self.cfg.seed)

    def configure_optimizers(self):
        if self.cfg.optim.name == "adam":
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.parameters()), lr=self.cfg.optim.params.lr)
        elif self.cfg.optim.name == "adamw":
            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, self.parameters()), lr=self.cfg.optim.params.lr)
        elif self.cfg.optim.name == "sgd":
            optimizer = optim.SGD(filter(lambda p: p.requires_grad, self.parameters()), lr=self.cfg.optim.params.lr)
        else:
            raise ValueError(self.cfg.optim.name)

        # For noam, we use noam scheduler
        if self.cfg.optim.use_sched:
            if self.cfg.optim.sched_name == "cosine":
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=self.cfg.optim.params.T_max, eta_min=self.cfg.optim.params.eta_min
                )
            else:
                raise NotImplementedError("Only Cosine scheduler or noam are supported for now")
        else:
            scheduler = None
        if scheduler is None:
            return optimizer
        else:
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": self.cfg.early_stop_measure,
                },
            }

    def get_text_weights(self, keyword: torch.Tensor, keyword_lengths) -> torch.Tensor:
        """
        Get text weights from the model.
        This method is used to get the text weights using the text_encoder  model, which can be used for keyword spotting.
        """
        if hasattr(self.model, "get_text_weights"):
            return self.model.get_text_weights(keyword, keyword_lengths)
        else:
            raise NotImplementedError("Model does not support get_text_weights method")

    def run_classifier(
        self, audio: torch.Tensor, text_weights: torch.Tensor, audio_length: torch.Tensor
    ) -> torch.Tensor:
        """
        Run the classifier on the audio and text weights.
        This method is used to run the classifier on the audio and text weights, which can be used for keyword spotting.
        """
        if hasattr(self.model, "run_classifier"):
            return self.model.run_classifier(audio, text_weights, audio_length)
        else:
            raise NotImplementedError("Model does not support run_classifier method")


class ConformerLightning(pl.LightningModule):
    def __init__(self, cfg):
        super(ConformerLightning, self).__init__()

        self.cfg = cfg

        self.train_loss_tracker = MeanMetric()
        self.val_loss_tracker = MeanMetric()
        self.val_auc = AUROC(task="binary")
        self.val_f1 = F1Score(task="binary")
        self.wer = WordErrorRate()
        self.tokenizer = tokenizer_factory(cfg.tokenizer)

        self.update_class_num(len(self.tokenizer.vocab) + 1)  # +1 for blank token
        self.model = models_factory(cfg.model)
        self.model.freeze(params=cfg.model)
        self.set_decoders(cfg)
        if cfg.loss.keyword.name == "bce":
            self.keyword_loss = nn.BCEWithLogitsLoss(reduction=cfg.loss.keyword.reduction)
        else:
            raise NotImplementedError("Only bce loss is supported for now")

        if cfg.loss.asr.name == "ctc":
            self.ctc_loss = nn.CTCLoss(
                blank=self.cfg.model.audio_encoder.n_classes - 1, reduction="none", zero_infinity=True
            )
        else:
            raise NotImplementedError("Only ctc loss is supported for now")

        self.train_keyword_loss_tracker = MeanMetric()
        self.train_asr_loss_tracker = MeanMetric()
        self.val_keyword_loss_tracker = MeanMetric()
        self.val_asr_loss_tracker = MeanMetric()
        self.val_eer = utils.EER()
        self.try_val_eer = MeanMetric()

        self.save_hyperparameters(cfg)
        self.prev_loader = -1

    def update_class_num(self, num_class):
        OmegaConf.set_struct(self.cfg, True)
        with open_dict(self.cfg):
            self.cfg.model.audio_encoder.n_classes = num_class

    def set_decoders(self, cfg):

        if cfg.loss.asr.name == "ctc":
            tokens_dict = dict(sorted(self.tokenizer.vocab.items(), key=lambda item: item[1]))
            tokens_dict[cfg.decoding.blank_token] = self.cfg.model.audio_encoder.n_classes
            from torchaudio.models.decoder import ctc_decoder, cuda_ctc_decoder

            self.decoder = ctc_decoder(
                tokens=list(tokens_dict),
                lexicon=None,
                lm=cfg.decoding.lm,
                nbest=cfg.decoding.nbest,
                beam_size=cfg.decoding.beam_size,
                beam_threshold=cfg.decoding.beam_threshold,
                lm_weight=cfg.decoding.lm_weight,
                blank_token=cfg.decoding.blank_token,
                sil_token=cfg.decoding.sil_token,
                unk_word=cfg.decoding.unk_word,
            )
            cuda_list = [cfg.decoding.blank_token] + list(tokens_dict)[:-1]  # HACKING- blank token must be in the start
            self.cude_decoder = cuda_ctc_decoder(
                tokens=cuda_list, nbest=cfg.decoding.nbest, beam_size=cfg.decoding.beam_size
            )

        else:
            raise NotImplementedError("Only ctc loss is supported for now")

    def update_hyperparams(self, cfg, save=False):
        self.set_decoders(cfg)
        self.cfg = cfg
        if save:
            self._set_hparams(cfg)
            self.model.freeze(params=cfg.model)

    def forward(self, x, xlens):
        # in lightning, forward defines the prediction/inference actions
        logits = self.model(x, xlens)
        return logits

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop. It is independent of forward

        device = self.device

        x, keyword, transcript, ids = batch

        xlens = torch.LongTensor([xi.shape[0] for xi in x]).to(device)
        if max(xlens) != self.cfg.model.max_context:
            max_zeros = torch.zeros((self.cfg.model.max_context, x[0].shape[1])).to(device)
            x.insert(0, max_zeros)
            x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)
            x_tensor = x_tensor[1:, :, :]
        else:
            x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)

        if self.cfg.dataset.name == "libriphrase":
            selected_keywords = keyword
            targets = (
                torch.tensor([key == trn for key, trn in zip(keyword, transcript)]).float().to(device).unsqueeze(1)
            )
        else:
            selected_keywords, targets = utils.aiola_sample_negative(
                keyword, transcript, self.tokenizer, self.model.encode_text, device, ids
            )
        selected_keyword_ids_list = self.tokenizer(selected_keywords)["input_ids"]
        selected_keyword_lengths = torch.LongTensor([len(item) for item in selected_keywords])
        select_keyword_ids_tensor = nn.utils.rnn.pad_sequence(
            [torch.LongTensor(item).to(device) for item in selected_keyword_ids_list],
            padding_value=self.tokenizer.pad_token_id,
            batch_first=True,
        )
        audio_encoding, emissions, emissions_lengths, keyword_logits = self.model(
            x_tensor, xlens, select_keyword_ids_tensor, selected_keyword_lengths
        )

        total_loss = 0
        if self.cfg.loss.keyword.weight > 0:
            keyword_loss = self.keyword_loss(keyword_logits, targets)
            total_loss += self.cfg.loss.keyword.weight * keyword_loss
            self.train_keyword_loss_tracker(keyword_loss)
            self.log(
                "train/keyword_loss",
                self.train_keyword_loss_tracker,
                on_step=True,
                on_epoch=False,
                prog_bar=False,
                sync_dist=True,
            )
        if self.cfg.loss.asr.weight > 0:

            try:
                target_transcript_list = self.tokenizer(transcript)["input_ids"]
            except:
                print(ids)
                raise ValueError("Error in tokenizer")
            target_lengths = torch.LongTensor([len(item) for item in target_transcript_list]).to(device)
            target_transcript_tensor = nn.utils.rnn.pad_sequence(
                [torch.LongTensor(item).to(device) for item in target_transcript_list],
                padding_value=self.tokenizer.pad_token_id,
                batch_first=True,
            )
            output_log_prob = torch.nn.functional.log_softmax(emissions, dim=2).transpose(0, 1)
            ctc_loss = self.ctc_loss(
                output_log_prob,
                target_transcript_tensor,
                input_lengths=emissions_lengths,
                target_lengths=target_lengths,
            )  # Log_probs, targets, input_lengths, target_lengths
            total_loss += self.cfg.loss.asr.weight * ctc_loss.mean()
            self.train_asr_loss_tracker(ctc_loss.mean())
            self.log(
                "train/asr_loss",
                self.train_asr_loss_tracker,
                on_step=True,
                on_epoch=False,
                prog_bar=False,
                sync_dist=True,
            )

        self.train_loss_tracker(total_loss)
        self.log("train/loss", self.train_loss_tracker, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        return total_loss.mean()

    def reset_val_matrics(self):
        self.val_loss_tracker.reset()
        self.val_keyword_loss_tracker.reset()
        self.val_asr_loss_tracker.reset()
        self.val_f1.reset()
        self.val_auc.reset()
        self.wer.reset()
        self.val_eer.reset()

    def on_train_epoch_end(self):
        # log epoch metric
        self.train_loss_tracker.reset()
        self.train_keyword_loss_tracker.reset()
        self.train_asr_loss_tracker.reset()
        self.reset_val_matrics()

    def validation_step(self, batch, batch_idx):
        return self.eval_step(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx, dataloader_idx=None):
        if self.prev_loader != dataloader_idx:
            self.reset_val_matrics()
            self.prev_loader = dataloader_idx
        return self.eval_step(batch, batch_idx, "test")

    def eval_step(self, batch, batch_idx, step_type, dataloader_idx=None):
        device = self.device

        x, selected_keywords, transcript, ids = batch

        xlens = torch.LongTensor([xi.shape[0] for xi in x]).to(device)
        if max(xlens) != self.cfg.model.max_context:
            max_zeros = torch.zeros((self.cfg.model.max_context, x[0].shape[1])).to(device)
            x.insert(0, max_zeros)
            x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)
            x_tensor = x_tensor[1:, :, :]
        else:
            x_tensor = nn.utils.rnn.pad_sequence(x, padding_value=0, batch_first=True)

        targets = (
            torch.tensor([key == trn for key, trn in zip(selected_keywords, transcript)])
            .float()
            .to(device)
            .unsqueeze(1)
        )

        selected_keyword_ids_list = self.tokenizer(selected_keywords)["input_ids"]
        selected_keyword_lengths = torch.LongTensor([len(item) for item in selected_keywords])
        select_keyword_ids_tensor = nn.utils.rnn.pad_sequence(
            [torch.LongTensor(item).to(device) for item in selected_keyword_ids_list],
            padding_value=self.tokenizer.pad_token_id,
            batch_first=True,
        )

        audio_encoding, emissions, emissions_lengths, keyword_logits = self.model(
            x_tensor, xlens, select_keyword_ids_tensor, selected_keyword_lengths
        )
        total_loss = 0
        if self.cfg.loss.keyword.weight > 0:
            keyword_loss = self.keyword_loss(keyword_logits, targets)
            total_loss += self.cfg.loss.keyword.weight * keyword_loss
            self.val_keyword_loss_tracker(keyword_loss)
            self.log(
                f"{step_type}/keyword_loss",
                self.val_keyword_loss_tracker,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
            )

        if self.cfg.loss.asr.weight > 0:
            try:
                target_transcript_list = self.tokenizer(transcript)["input_ids"]
            except:
                print(ids)
                raise ValueError("Error in tokenizer")
            target_lengths = torch.LongTensor([len(item) for item in target_transcript_list]).to(device)
            target_transcript_tensor = nn.utils.rnn.pad_sequence(
                [torch.LongTensor(item).to(device) for item in target_transcript_list],
                padding_value=self.tokenizer.pad_token_id,
                batch_first=True,
            )
            output_log_prob = torch.nn.functional.log_softmax(emissions, dim=2).transpose(0, 1)
            ctc_loss = self.ctc_loss(
                output_log_prob,
                target_transcript_tensor,
                input_lengths=emissions_lengths,
                target_lengths=target_lengths,
            )  # Log_probs, targets, input_lengths, target_lengths
            total_loss += self.cfg.loss.asr.weight * ctc_loss.mean()
            self.val_asr_loss_tracker(ctc_loss.mean())
            self.log(
                f"{step_type}/asr_loss",
                self.val_asr_loss_tracker,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
            )
            # cude_decoder exist just from torch 2.1.0 - and we need cuda 11.8 for that
            # move to cpu for decoding
            if device == "cpu":
                pred_transcripts_ids = self.decoder(
                    torch.nn.functional.softmax(emissions, dim=2).cpu(), emissions_lengths.cpu()
                )
                pred_transcripts_tokens = [t[0].tokens for t in pred_transcripts_ids]
            else:
                emissions_roll = torch.roll(
                    emissions, 1, dims=2
                )  # roll to get blank token in the start (cuda decoder support blank only in the start)
                pred_transcripts_ids = self.cude_decoder(
                    torch.nn.functional.log_softmax(emissions_roll, dim=2).contiguous(),
                    emissions_lengths.contiguous().int(),
                )
                # roll back the pred_transcripts_ids (for decoding)
                pred_transcripts_tokens = [(torch.tensor(t[0].tokens) - 1).tolist() for t in pred_transcripts_ids]

            pred_transcripts_str = self.tokenizer.batch_decode(pred_transcripts_tokens)

            wer = self.wer(pred_transcripts_str, transcript)

        if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
            print(ids)
            raise ValueError("eval Loss is nan")

        self.val_loss_tracker(total_loss)

        f1 = self.val_f1(keyword_logits, targets)
        auc = self.val_auc(keyword_logits, targets)
        val_eer = self.val_eer(F.sigmoid(keyword_logits), targets)

        self.log(
            f"{step_type}/loss", self.val_loss_tracker, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True
        )
        self.log(f"{step_type}/auc", self.val_auc, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log(f"{step_type}/f1", self.val_f1, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log(f"{step_type}/eer", self.val_eer, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

    def on_validation_start(self):
        self.on_eval_start("val")

    def on_test_start(self):
        self.on_eval_start("test")

    def on_eval_start(self, step_type):
        utils.ensure_reproducibility(self.cfg.seed)

    def configure_optimizers(self):
        if self.cfg.optim.name == "adam":
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.parameters()), lr=self.cfg.optim.params.lr)
        elif self.cfg.optim.name == "adamw":
            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, self.parameters()), lr=self.cfg.optim.params.lr)
        elif self.cfg.optim.name == "sgd":
            optimizer = optim.SGD(filter(lambda p: p.requires_grad, self.parameters()), lr=self.cfg.optim.params.lr)
        else:
            raise ValueError(self.cfg.optim.name)

        # For noam, we use noam scheduler
        if self.cfg.optim.use_sched:
            if self.cfg.optim.sched_name == "cosine":
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=self.cfg.optim.params.T_max, eta_min=self.cfg.optim.params.eta_min
                )
            else:
                raise NotImplementedError("Only Cosine scheduler or noam are supported for now")
        else:
            scheduler = None
        if scheduler is None:
            return optimizer
        else:
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": self.cfg.early_stop_measure,
                },
            }

    def get_text_weights(self, keyword: torch.Tensor, keyword_lengths) -> torch.Tensor:
        """
        Get text weights from the model.
        This method is used to get the text weights using the text_encoder  model, which can be used for keyword spotting.
        """
        if hasattr(self.model, "get_text_weights"):
            return self.model.get_text_weights(keyword, keyword_lengths)
        else:
            raise NotImplementedError("Model does not support get_text_weights method")

    def run_classifier(
        self, audio: torch.Tensor, text_weights: torch.Tensor, audio_length: torch.Tensor
    ) -> torch.Tensor:
        """
        Run the classifier on the audio and text weights.
        This method is used to run the classifier on the audio and text weights, which can be used for keyword spotting.
        """
        if hasattr(self.model, "run_classifier"):
            return self.model.run_classifier(audio, text_weights, audio_length)
        else:
            raise NotImplementedError("Model does not support run_classifier method")
