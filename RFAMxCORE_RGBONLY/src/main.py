import argparse, os, logging, time
from torch.utils.data import DataLoader
from torch import nn
import torch
from torch import optim
from rgb_frequency_attention_module import RFAM
from datasets.ff import FFpp
from datasets.inference_dataset import InferenceDataset

from xception import xception

from trainer import Trainer
from inference import Inference

from transform import TwoTransform, get_augs
from consistency_loss import ConsistencyCos, ConsistencyL2, ConsistencyL1

from utils import log_print

import mlflow

torch.multiprocessing.set_sharing_strategy("file_system")

def main(args):
    save_dir = os.path.join("ckpt", args.dataset, args.exp_name, args.model_name)
    os.makedirs(save_dir, exist_ok=True)

    logfile = '{}/{}.log'.format(save_dir, time.strftime("%Y%m%d_%H%M%S", time.localtime()))
    logging.basicConfig(filename=logfile, level=logging.INFO)
    logger = logging.getLogger()

    log_print("args: {}".format(args))

    # model
    if args.model_name == "xception":
        model = xception(pretrained=True, num_classes=2)
    else:
        raise NotImplementedError
    if torch.cuda.is_available():
        model = model.cuda()

    # module models
    rfam_low  = RFAM(2 * 728)
    rfam_mid  = RFAM(2 * 728)
    rfam_high = RFAM(2 * 2048)

    if torch.cuda.is_available():
        rfam_low  = rfam_low.cuda()
        rfam_mid  = rfam_mid.cuda()
        rfam_high = rfam_high.cuda()

    # transforms
    train_augs = get_augs(name=args.aug_name, norm=args.norm, size=args.size)
    if args.consistency != "None":
        train_augs = TwoTransform(train_augs)
    log_print("train aug:{}".format(train_augs))
    test_augs = get_augs(name="None", norm=args.norm, size=args.size)
    log_print("test aug:{}".format(test_augs))

    # dataset
    if args.dataset == "ff":
        train_dataset = FFpp(args.root, "train", train_augs, num_classes=args.num_classes, quality=args.ff_quality)
        test_dataset  = FFpp(args.root, "test",  test_augs,  num_classes=args.num_classes, quality=args.ff_quality)
    else:
        raise NotImplementedError

    log_print("len train dataset:{}".format(len(train_dataset)))
    log_print("len test dataset:{}".format(len(test_dataset)))

    # dataloader
    trainloader = DataLoader(train_dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers
    )
    testloader = DataLoader(test_dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers
    )

    if args.num_classes == 2:
        ce_weight = [args.real_weight, 1.0]
    else:
        raise NotImplementedError

    # CrossEntropy Loss
    weight = torch.Tensor(ce_weight)
    if torch.cuda.is_available():
        weight = weight.cuda()
    loss_fn = nn.CrossEntropyLoss(weight)

    if args.consistency == "None":
        consistency_fn = None
    else:
        if args.consistency == "cos":
            consistency_fn = ConsistencyCos()
        elif args.consistency == "L2":
            consistency_fn = ConsistencyL2()
        elif args.consistency == "L1":
            consistency_fn = ConsistencyL1()
        else:
            raise NotImplementedError
        log_print("consistency loss function: {}, rate:{}".format(consistency_fn, args.consistency_rate))

    # optimizer
    if args.optimizer == "adam":
        optimizer = optim.Adam(params=model.parameters(), lr=args.lr)
    else:
        raise NotImplementedError
    log_print("optimizer: {}".format(optimizer))

    if args.load_model_path is not None:
        log_print('==> Resuming from checkpoint..')
        checkpoint = torch.load(args.load_model_path, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        rfam_low.load_state_dict(checkpoint["rfam_low"])
        rfam_mid.load_state_dict(checkpoint["rfam_mid"])
        rfam_high.load_state_dict(checkpoint["rfam_high"])
        best_recond = {
            "acc":   checkpoint['acc'],
            "auc":   checkpoint['auc'],
            "epoch": checkpoint['epoch'],
        }
        start_epoch = checkpoint['epoch'] + 1
        log_print("start from best recode: {}".format(best_recond))
    else:
        best_recond = {"acc": 0, "auc": 0, "epoch": -1, "tdr3": 0, "tdr4": 0}
        start_epoch = 0

    if args.mode == "train":
        # MLflow: one run per training session, named after exp_name
        mlflow.set_experiment(args.exp_name)
        with mlflow.start_run(run_name="{}_{}".format(args.model_name, time.strftime("%Y%m%d_%H%M%S"))):

            # Log all hyperparameters
            mlflow.log_params({
                "model_name":        args.model_name,
                "dataset":           args.dataset,
                "ff_quality":        args.ff_quality,
                "num_classes":       args.num_classes,
                "batch_size":        args.batch_size,
                "lr":                args.lr,
                "optimizer":         args.optimizer,
                "epochs":            args.epochs,
                "aug_name":          args.aug_name,
                "norm":              args.norm,
                "size":              args.size,
                "consistency":       args.consistency,
                "consistency_rate":  args.consistency_rate,
                "real_weight":       args.real_weight,
                "amp":               args.amp,
                "seed":              args.seed,
                "start_epoch":       start_epoch,
            })

            trainer = Trainer(
                train_loader=trainloader,
                test_loader=testloader,
                model=model,
                optimizer=optimizer,
                rfam_low=rfam_low,
                rfam_mid=rfam_mid,
                rfam_high=rfam_high,
                loss_fn=loss_fn,
                consistency_fn=consistency_fn,
                consistency_rate=args.consistency_rate,
                log_interval=args.log_interval,
                best_recond=best_recond,
                save_dir=save_dir,
                exp_name=args.exp_name,
                amp=args.amp)

            for epoch_idx in range(start_epoch, args.epochs):
                trainer.train_epoch(epoch_idx)
                trainer.test_epoch(epoch_idx)

    else:
        print("Inference mode...")
        print("=" * 20)

        Errors = {"DF": ["DF", "FS", "NT", "F2F"], "FS": ["DF", "FS", "NT", "F2F"], "NT": ["DF", "FS", "NT", "F2F"], "F2F": ["DF", "FS", "NT", "F2F"]}
        list_of_subsets = ["DF", "FS", "NT", "F2F", "NTIRE"]

        models_dir = r"./ckpt/CORExRFAM_Models"

        for model_name in os.listdir(models_dir):
            print(model_name)
            print("=" * 20)

            model_subset_name = model_name.split("_")[0]
            for subset_name in list_of_subsets:
                if subset_name not in Errors[model_subset_name]:
                    continue

                infe_dataset = InferenceDataset(
                    root="/home/mahdi/Ubuntu_Projects/RFAM_/FF++_low_quality_test_only",
                    transform=test_augs,
                    fake_types=[subset_name],
                    data_subfolder="inference",
                    return_path=True
                )

                infeloader = DataLoader(infe_dataset,
                    batch_size=1,
                    shuffle=args.shuffle,
                    num_workers=args.num_workers
                )

                inference = Inference(
                    subset_name=(subset_name),
                    output_data_path=f"Test_FF++/CORExRFAM-RESULTS-24",
                    data_loader=infeloader,
                    model=model,
                    loss_fn=loss_fn,
                    rfam_low=rfam_low,
                    rfam_mid=rfam_mid,
                    rfam_high=rfam_high,
                )
                inference.load_and_inference(model_path=os.path.join(models_dir, model_name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    arg = parser.add_argument

    arg('--num-classes', type=int, default=2)

    # consistency loss
    arg('--consistency', type=str, default="cos")
    arg('--consistency-rate', type=float, default=100.0)

    # transforms
    arg('--aug-name', type=str, default="DFDC_selim")
    arg('--norm', type=str, default="0.5")
    arg('--size', type=int, default=299)

    # dataset
    arg('--dataset', type=str, default='ff')
    arg('--ff-quality', type=str, default='c23', choices=['c23', 'c40', 'raw'])
    arg('--root', type=str, default='/storage/users/masefi/deepFakeDetection/Github/Data/FF_nys_prep_with_mask')
    arg('--batch-size', type=int, default=4)
    arg('--num-workers', type=int, default=8)
    arg('--shuffle', type=bool, default=True)

    arg('--real-weight', type=float, default=4.0)

    # optimizer
    arg('--optimizer', type=str, default="adam")
    arg('--lr', type=float, default=0.0002)

    arg('--exp-name', type=str, default='rgb_only_with_two_cons_loss_3mid_7last')

    arg('--gpus', type=str, default='0')

    arg('--log-interval', type=int, default=100)

    arg("--epochs", type=int, default=30)
    arg("--load-model-path", type=str, default=None)

    arg("--model-name", type=str, default="xception")

    arg("--amp", default=False, action='store_true')

    arg("--seed", type=int, default=3407)  # https://arxiv.org/abs/2109.08203

    arg("--mode", type=str, default="train")

    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    main(args)