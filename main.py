import argparse
import os
import time
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from configs import get_cfg_defaults
from utils import set_seed, mkdir, graph_collate_func
from dataloader import DTIDataset
from model import Redumixdti
from trainer import Trainer

parser = argparse.ArgumentParser(description='Drug-Target Interaction Prediction')
parser.add_argument('--cfg', required=True, type=str)      # ./configs/ReduMixDTI.yaml
parser.add_argument('--outname', required=True, type=str)  # model_training
parser.add_argument('--data', required=True, type=str)     # human / biosnap / bindingdb
parser.add_argument('--num_worker', required=True, type=int)  # 0
args = parser.parse_args()


def main():
    torch.cuda.empty_cache()
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.cfg)
    set_seed(cfg.Global.Seed)
    print(f"Config yaml: {args.cfg}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}")

    datafolder = f'{cfg.Data.Path}/{args.data}'
    outfolder = f'./output/{args.outname}' if device == torch.device(
        'cpu') else f'{cfg.Result.Output_Dir}/{args.outname}'
    mkdir(outfolder)
    print(f'datafolder: {datafolder}\noutput_folder: {outfolder}')

    # load data
    full_data = pd.read_csv(os.path.join(datafolder, 'full.csv'))
    full_data = full_data.sample(frac=1, random_state=cfg.Global.Seed).reset_index(drop=True)
    n = len(full_data)
    n_test = int(n * 0.1)
    test_data = full_data.iloc[:n_test].reset_index(drop=True)
    remain_data = full_data.iloc[n_test:].reset_index(drop=True)
    n_fold = len(remain_data) // 5

    fold_metrics = []

    for fold in range(5):
        val_start = fold * n_fold
        val_end = val_start + n_fold if fold < 4 else len(remain_data)
        val_data = remain_data.iloc[val_start:val_end].reset_index(drop=True)
        train_data = pd.concat(
            [remain_data.iloc[:val_start], remain_data.iloc[val_end:]]
        ).reset_index(drop=True)

        fold_outfolder = os.path.join(outfolder, f'fold_{fold}')
        mkdir(fold_outfolder)
        print(f"\n{'=' * 30} Fold {fold} {'=' * 30}")
        print(f"train: {len(train_data)}, val: {len(val_data)}, test: {len(test_data)}")
        print(f"fold output_folder: {fold_outfolder}")

        train_dataset = DTIDataset(train_data.index.values, train_data,
                                   max_drug_nodes=cfg.Drug.Max_Nodes,
                                   max_protein_length=cfg.Protein.Max_Length)
        val_dataset = DTIDataset(val_data.index.values, val_data,
                                 max_drug_nodes=cfg.Drug.Max_Nodes,
                                 max_protein_length=cfg.Protein.Max_Length)
        test_dataset = DTIDataset(test_data.index.values, test_data,
                                  max_drug_nodes=cfg.Drug.Max_Nodes,
                                  max_protein_length=cfg.Protein.Max_Length)

        print('*' * 25, f'Begin training fold {fold}', '*' * 25)

        params = {'batch_size': cfg.Global.Batch_Size, 'shuffle': True,
                  'num_workers': args.num_worker, 'drop_last': True,
                  'collate_fn': graph_collate_func}

        train_generator = DataLoader(train_dataset, **params)
        params['shuffle'] = False
        params['drop_last'] = False
        val_generator = DataLoader(val_dataset, **params)
        test_generator = DataLoader(test_dataset, **params)
        model = Redumixdti(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.Global.LR)
        loss = nn.CrossEntropyLoss()

        with open(os.path.join(fold_outfolder, "model_configs.txt"), "w") as f:
            f.write(str(cfg))
        with open(os.path.join(fold_outfolder, "model_architecture.txt"), "w") as wf:
            wf.write(str(model))

        start = time.time()
        trainer = Trainer(model, opt, loss, device,
                          train_generator, val_generator, test_generator,
                          cfg, fold_outfolder)
        trainer.set_tensorboard(path=fold_outfolder)
        metrics = trainer.train()
        end = time.time()

        if isinstance(metrics, dict):
            metrics = dict(metrics)
            metrics['fold'] = fold
            fold_metrics.append(metrics)

        print(f"Fold {fold} done. Time: {round((end - start) / 60, 2)} min")

    if len(fold_metrics) > 0:
        df = pd.DataFrame(fold_metrics)
        # 把 fold 放到第一列
        cols = ['fold'] + [c for c in df.columns if c != 'fold']
        df = df[cols]
        summary_path = os.path.join(outfolder, 'cv_results.csv')
        df.to_csv(summary_path, index=False)
        print(f"\nSaved CV summary to: {summary_path}")

        print("\n==== 5-Fold CV Summary ====")
        for col in df.columns:
            if col == 'fold':
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                print(f"{col}: {df[col].mean():.4f} ± {df[col].std():.4f}")
    else:
        print("\n[Note] Trainer.train() 未返回 dict，未生成 cv_results.csv。"
              "每折结果仍保存在各自的 fold_i 子目录中。")


if __name__ == '__main__':
    main()