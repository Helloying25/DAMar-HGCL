import random
import json
from pathlib import Path
import hashlib
import numpy as np
import torch
from datetime import datetime

from utils.data import (
    load_ACM_data,
    load_DBLP_data,
    load_IMDB_data,
    load_YELP_data,
    load_Aminer_data,
    load_FreeBase_data,
)
from utils.config import parse_args
from utils.eval_tools import evaluate_results_nc_detail
from models.damarhgcl import DAMarHGCL


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def trainandeval(
    args, ADJ, NS, MG, features, labels, num_classes, train_idx, val_idx, test_idx, type_mask
):
    nb_nodes = features[0].shape[0]
    num_classes_val = int(labels.max()) + 1
    device = args["device"]

    started = datetime.now().astimezone()
    name = f"{args['dataset']}_{args['seed']}_{started:%Y%m%d_%H%M%S_%f}"
    run = Path("results") / name
    run.mkdir(parents=True, exist_ok=False)
    ckpt_path = run / "best.pt"
    (run / "config.json").write_text(json.dumps(args, indent=2), encoding="utf8")

    features = [
        f.to(device) if isinstance(f, torch.Tensor) else torch.FloatTensor(f).to(device)
        for f in features
    ]
    ADJ = ADJ.to(device) if isinstance(ADJ, torch.Tensor) else torch.FloatTensor(ADJ).to(device)
    MG = [
        m.to(device) if isinstance(m, torch.Tensor) else torch.FloatTensor(m).to(device) for m in MG
    ]
    labels_t = (
        labels.to(device)
        if isinstance(labels, torch.Tensor)
        else torch.LongTensor(labels).to(device)
    )

    model = DAMarHGCL(
        topo_dim=ADJ.shape[1],
        hidden_dim=args["hidden_dim"],
        feats_dim_list=[f.shape[1] for f in features],
        feat_drop=args["feat_drop"],
        att_drop=args["att_drop"],
        mp_num=len(MG),
    ).to(device)

    lt_report = model.prepare_lt_and_sample(args, features)

    set_random_seed(args["seed"])

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args["lr"], weight_decay=args["weight_decay"]
    )

    best_loss = float("inf")
    best_epoch = -1
    patience_counter = 0

    for epoch in range(args["num_epochs"]):
        optimizer.zero_grad()
        model.train()

        model.sample_structured_pairs(
            num_nodes=nb_nodes,
            num_neg_trees=args["num_neg_trees"],
            num_leaves_per_tree=args["num_leaves_per_tree"],
            num_random_per_tree=args["num_random_per_tree"],
            num_lt_pos=args["num_lt_pos"],
            seed=args["seed"] + epoch,
        )

        z_mg, h = model(features, ADJ, MG, args["L_norm"])

        loss, loss_root, loss_leaf, loss_main = model.compute_structured_manifold_loss(
            z_mg,
            h,
            margin_root=args["margin_root"],
            margin_leaf=args["margin_leaf"],
            margin_random_base=args["margin_random_base"],
            lambda_main=args["lambda_main"],
            lambda_root=args["lambda_root"],
            lambda_leaf=args["lambda_leaf"],
            use_coupled_loss=args["use_coupled_loss"],
            device=device,
        )

        loss = loss * args["w_loss"]

        print(
            f"Epoch {epoch+1:04d}: loss={loss.item():.6f}, loss_root={loss_root:.6f}, loss_leaf={loss_leaf:.6f}, loss_main={loss_main:.6f}"
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch+1}")
        loss.backward()
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= args["patience"]:
                print(f"Early Stopping at Epoch {epoch+1}")
                break

    print(f"Loaded Best Model from Epoch {best_epoch}, loss={best_loss:.6f}")

    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()

    with torch.no_grad():
        z = model.embed(features, ADJ, MG, args["L_norm"])

    eval_x = z[test_idx].detach().cpu().numpy()
    eval_y = labels_t[test_idx].cpu().numpy()

    np.savez_compressed(run / "evaluation.npz", embeddings=eval_x, labels=eval_y, indices=test_idx)
    metrics = evaluate_results_nc_detail(
        eval_x, eval_y, num_classes_val, verbose=False, clustering=args["clustering"]
    )
    metrics = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in metrics.items()}
    for i, fraction in enumerate(metrics["train_ratios"]):
        print(
            f"train={fraction:.2f} Macro-F1={metrics['macro_mean'][i]:.6f} "
            f"std={metrics['macro_std'][i]:.6f} Micro-F1={metrics['micro_mean'][i]:.6f} "
            f"std={metrics['micro_std'][i]:.6f}"
        )
    if args["clustering"]:
        print(f"NMI={metrics['nmi_mean']:.6f} ARI={metrics['ari_mean']:.6f}")
    result = dict(
        started=started.isoformat(),
        finished=datetime.now().astimezone().isoformat(),
        config=args,
        best_epoch=best_epoch,
        last_epoch=epoch + 1,
        best_loss=best_loss,
        forest=lt_report,
        eval_pool_size=len(eval_y),
        pool_sha256=hashlib.sha256(np.asarray(test_idx, dtype="<i8").tobytes()).hexdigest(),
        metrics=metrics,
    )
    payload = json.dumps(result, indent=2, allow_nan=False)
    (run / "metrics.json").write_text(payload, encoding="utf8")
    if args.get("result_file"):
        dest = Path(args["result_file"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x", encoding="utf8") as f:
            f.write(payload)
    print("Results saved to", run)
    return result


def main():
    parser, args, params = parse_args()

    if args.result_file and (params["repeat"] != 1 or Path(args.result_file).exists()):
        parser.error("--result_file needs a new path and repeat=1")
    for field in (
        "num_epochs",
        "patience",
        "repeat",
        "num_neg_trees",
        "num_leaves_per_tree",
        "num_random_per_tree",
        "lt_dc",
        "lt_num",
        "hidden_dim",
    ):
        if params[field] <= 0:
            parser.error(f"{field} must be positive")
    if params["num_lt_pos"] < 0 or params["seed"] < 0:
        parser.error("num_lt_pos and seed must be nonnegative")
    if args.split_file and args.dataset not in ("ACM", "IMDB"):
        parser.error("--split_file is supported only for ACM and IMDB")
    if args.ratio is not None:
        if args.dataset not in ("IMDB", "Aminer", "FreeBase"):
            parser.error("--ratio is unavailable for this dataset")
        if args.dataset == "IMDB":
            if args.split_file or args.ratio not in (20, 40, 60):
                parser.error("Choose an IMDB split file or ratio 20, 40 or 60")
            params["split_file"] = None
    if args.show_config:
        out = {k: v for k, v in params.items() if k != "show_config"}
        print(json.dumps(out, indent=2, sort_keys=True))
        return
    params.pop("show_config", None)
    print(json.dumps(params, sort_keys=True))

    set_random_seed(params["seed"])

    dataset_name = params["dataset"]
    if dataset_name == "ACM":
        data = load_ACM_data(prefix=params.get("data_prefix"), split_file=params.get("split_file"))
    elif dataset_name == "DBLP":
        data = load_DBLP_data(prefix=params.get("data_prefix"))
    elif dataset_name == "IMDB":
        data = load_IMDB_data(
            prefix=params.get("data_prefix"),
            ratio=params.get("ratio"),
            split_file=params.get("split_file"),
        )
    elif dataset_name == "YELP":
        data = load_YELP_data(prefix=params.get("data_prefix"))
    elif dataset_name == "Aminer":
        data = load_Aminer_data(
            prefix=params.get("data_prefix"),
            ratio=params["ratio"] if params.get("ratio") is not None else 20,
        )
    elif dataset_name == "FreeBase":
        data = load_FreeBase_data(
            prefix=params.get("data_prefix"),
            ratio=params["ratio"] if params.get("ratio") is not None else 20,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if len(data) == 10:
        ADJ, NS, MG, features, labels, num_classes, train_idx, val_idx, test_idx, type_mask = data
    else:
        ADJ, NS, MG, features, labels, num_classes, train_idx, val_idx, test_idx, type_mask, pos = (
            data
        )

    test_idx = np.asarray(test_idx)
    if (
        test_idx.ndim != 1
        or not len(test_idx)
        or not np.issubdtype(test_idx.dtype, np.integer)
        or test_idx.min() < 0
        or test_idx.max() >= features[0].shape[0]
        or np.unique(test_idx).size != len(test_idx)
    ):
        raise ValueError("test_idx must contain unique, in-range target node indices")
    for r in range(params.get("repeat", 1)):
        run_params = dict(params, seed=params["seed"] + r)
        set_random_seed(run_params["seed"])
        print(f"Run seed = {run_params['seed']}")
        trainandeval(
            run_params,
            ADJ,
            NS,
            MG,
            features,
            labels,
            num_classes,
            train_idx,
            val_idx,
            test_idx,
            type_mask,
        )


if __name__ == "__main__":
    main()
