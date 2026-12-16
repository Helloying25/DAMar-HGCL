import argparse
import torch

DATASETS = ("ACM", "DBLP", "IMDB", "YELP", "Aminer", "FreeBase")


def list_datasets():
    return list(DATASETS)


def build_parser():
    parser = argparse.ArgumentParser(description="DAMarHGCL")
    parser.add_argument("--dataset", type=str, default="ACM", choices=list_datasets())
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--show-config", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--att_drop", type=float, default=0.0)
    parser.add_argument("--feat_drop", type=float, default=0.5)
    parser.add_argument("--L_norm", type=int, default=2)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_epochs", type=int, default=1000)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--w_loss", type=float, default=1.0)
    parser.add_argument("--lambda_root", type=float, default=0.01)
    parser.add_argument("--lambda_leaf", type=float, default=0.1)
    parser.add_argument("--lambda_main", type=float, default=1.0)
    parser.add_argument("--margin_root", type=float, default=1.0)
    parser.add_argument("--margin_leaf", type=float, default=0.5)
    parser.add_argument("--margin_random_base", type=float, default=0.5)
    parser.add_argument("--margin_offset", type=float, default=0.5)
    parser.add_argument("--num_neg_trees", type=int, default=10)
    parser.add_argument("--num_leaves_per_tree", type=int, default=8)
    parser.add_argument("--num_random_per_tree", type=int, default=8)
    parser.add_argument("--num_lt_pos", type=int, default=0)
    parser.add_argument("--lt_num", type=int, default=10)
    parser.add_argument("--lt_dc", type=float, default=0.1)
    parser.add_argument("--lt_metric", type=str, default="l2")
    parser.add_argument("--use_coupled_loss", type=str.lower, default="true", choices=["true", "false"])
    parser.add_argument("--data_prefix", type=str, default=None)
    parser.add_argument("--result_file", type=str, default=None)
    parser.add_argument("--ratio", type=int, default=None)
    parser.add_argument("--split_file", type=str, default=None)
    parser.add_argument("--clustering", action="store_true")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    params = vars(args).copy()
    params["use_coupled_loss"] = params["use_coupled_loss"] == "true"
    return parser, args, params
