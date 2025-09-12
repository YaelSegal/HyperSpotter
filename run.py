import os

import hydra
import torch
from omegaconf import DictConfig
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint

from src.datasets.dataset import KeywordsLightningData
from src.models import ConformerLightning, WhisperLightning, save_model
from src.utils.utils import ensure_reproducibility, init_loggers


@hydra.main(config_path="configs", config_name="hyper_spotter_whisper")
def main(cfg: DictConfig):
    if cfg.exp_type == "whisper_hyper":
        lightning_module = WhisperLightning
    elif cfg.exp_type == "conformer_hyper":
        lightning_module = ConformerLightning
    else:
        raise NotImplementedError

    # Logger settings====================================================
    if not os.path.exists(cfg.model_save_dir):
        os.makedirs(cfg.model_save_dir)
    ensure_reproducibility(cfg.seed)
    my_data_moudule = KeywordsLightningData(cfg)
    # encoder_model
    if cfg.initmodel:
        print(f"Load model from {cfg.initmodel}")
        model = lightning_module.load_from_checkpoint(cfg.initmodel)
        if cfg.inference:
            model.update_hyperparams(cfg)
        else:
            model.update_hyperparams(cfg, save=True)
    else:
        model = lightning_module(cfg)

    # training
    early_stop = EarlyStopping(
        monitor=cfg.early_stop_measure, patience=cfg.patience, verbose=True, mode=cfg.early_stop_mode
    )

    loggers_list = init_loggers(cfg)
    model_path = os.path.join(cfg.model_save_dir, cfg.exp_name)
    checkpoint = ModelCheckpoint(
        dirpath=model_path,
        save_top_k=1,
        verbose=True,
        monitor=cfg.early_stop_measure,
        mode=cfg.early_stop_mode,
        every_n_epochs=1,
        every_n_train_steps=0,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    callbacks_list = [checkpoint, early_stop, lr_monitor]

    if cfg.initmodel and cfg.logging.wandb_id:
        min_epochs = int(cfg.initmodel.split("/")[-1].split("=")[1].split("-")[0]) + 1
        ckpt_path = cfg.initmodel
        print("restore")
    else:
        min_epochs = 1
        ckpt_path = None
        print("new training")
    if cfg.gpu <= 0:
        accelerator = "cpu"
        devices = 16
    else:
        accelerator = "gpu"
        devices = cfg.gpu

    trainer = Trainer(
        logger=loggers_list,
        check_val_every_n_epoch=1,
        min_epochs=min_epochs,
        max_epochs=cfg.max_epochs,
        callbacks=callbacks_list,
        accelerator=accelerator,
        devices=devices,
        strategy="ddp_find_unused_parameters_true",
        log_every_n_steps=30,
        accumulate_grad_batches=cfg.gradient_accumulation_steps,
    )

    if not cfg.inference:

        trainer.fit(model, datamodule=my_data_moudule, ckpt_path=ckpt_path)
        if cfg.dataset.test_file_path:
            torch.distributed.destroy_process_group()
            if trainer.is_global_zero:
                test_trainer = Trainer(
                    logger=loggers_list,
                    check_val_every_n_epoch=1,
                    min_epochs=min_epochs,
                    max_epochs=cfg.max_epochs,
                    callbacks=[checkpoint, early_stop, lr_monitor],
                    accelerator=accelerator,
                    strategy="ddp_find_unused_parameters_true",
                    devices=1,
                    accumulate_grad_batches=cfg.gradient_accumulation_steps,
                )

                test_trainer.test(model, datamodule=my_data_moudule, ckpt_path="best")
    else:
        trainer.test(model, datamodule=my_data_moudule)


if __name__ == "__main__":
    main()
