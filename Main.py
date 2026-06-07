"""
@Time : 2025/7/17 16:19
@Auth ： Weiming
@github : https://github.com/Weimingai
@Blog : https://www.cnblogs.com/weimingai/
@File ：Test.py
@IDE ：PyCharm
@Motto：ABC(Always Be Coding)
"""

import time
from datetime import timedelta
import torch
import joblib
import numpy as np

from Utils.GraphSMOTE import GraphSMOTE
from Utils.bat import HeteroBatAugmenter, BATAugmenterWrapper
from Utils.build_model import build_model
from Utils.evaluate import evaluate
from Utils.train_one_epoch import train_one_epoch
from Utils.train_with_GraphSMOTE import train_with_GraphSMOTE
from Utils.train_with_bat import train_with_bat
from Utils.train_with_bat_GraphSMOTE import train_with_bat_GraphSMOTE
from Utils.utils import set_seed, save_training_loss, save_test_results
import warnings
import argparse
warnings.filterwarnings("ignore")


# Add argument parsing at the beginning of the file
def parse_args():
    parser = argparse.ArgumentParser(description='HAN Model Training')
    # 1. Model Building
    parser.add_argument('--mode_type', type=str, default='GEGL', help='Select model type: GEGL')
    parser.add_argument('--loss_type', type=str, default='ce', choices=['ce', 'focal'],
                        help='Loss function type: CE (Cross Entropy) or Focal Loss')

    # 2. Training Parameters
    parser.add_argument('--epoch', type=int, default=200, help='Total training epochs')
    parser.add_argument('--early_stop', default=True, help='Whether to enable early stopping')
    parser.add_argument('--patience', type=int, default=30, help='Patience for early stopping (in epochs)')

    # 3. Run Mode Parameters
    parser.add_argument('--resume', type=str, default='', help='Resume model from specified path')
    parser.add_argument('--only_eval', default=False,  help='Only evaluate, no training')
    parser.add_argument('--if_train', default=True,  help='Enable training mode')

    parser.add_argument('--augmentation', default=True, help='Whether to enable BAT data augmentation')
    parser.add_argument('--use_aug_prob', type=float, default= 0.7, help='Probability of using augmented data (0-1)')
    parser.add_argument('--if_GraphSMOTE', default=False, help='Whether to enable GraphSMOTE data augmentation')
    parser.add_argument('--GraphSMOTE_ratio', type=float, default=0.7, help='Probability of using GraphSMOTE augmented data (0-1)')

    # 4. Output Parameters
    parser.add_argument('--output_model_name', type=str, default='Output/', help='Output saved model name')
    parser.add_argument('--save_test_results',  default=True, help='Save test results')
    parser.add_argument('--output_path', type=str, default='Results/', help='Result save path')

    # 5. Device Parameters
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        choices=['cuda', 'cpu'],
                        help='Select running device: cuda or cpu (auto-select available device by default)')

    return parser.parse_args()

def main(args, fold_num):
    class_names = ['Non-invasive', 'Micro-invasive', 'Invasive']

    # -------0 Set random seed for reproducibility
    seed = 42
    set_seed(seed)

    # -------1 Load Data
    # Graph
    hetero_graph = torch.load('hetero_graph.pt').to(device) # wxw_merged
    # K-Fold indices of Patients
    k_fold_indices = joblib.load('CV_Splits.joblib')

    patient_indices = hetero_graph.nodes('patient')

    train_idx = k_fold_indices[fold_num]['train'].copy()
    val_idx = k_fold_indices[fold_num]['val'].copy()
    test_idx = k_fold_indices[fold_num]['test'].copy()

    train_mask = torch.zeros(len(patient_indices), dtype=torch.bool)
    val_mask = torch.zeros(len(patient_indices), dtype=torch.bool)
    test_mask = torch.zeros(len(patient_indices), dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    hetero_graph.nodes['patient'].data['train_mask'] = train_mask.to(device)
    hetero_graph.nodes['patient'].data['val_mask'] = val_mask.to(device)
    hetero_graph.nodes['patient'].data['test_mask'] = test_mask.to(device)

    print(hetero_graph.nodes['patient'].data['features'].shape)


    # ------ 2 Build Model
    # Assuming reverse edges have been added
    meta_paths = [
        [('patient', 'has_ct', 'ct'), ('ct', 'rev_has_ct', 'patient')],  # patient-CT-patient
        [('patient', 'has_ct', 'ct'), ('ct', 'has_nodule', 'nodule'),
         ('nodule', 'rev_has_nodule', 'ct'), ('ct', 'rev_has_ct', 'patient')]  # patient-CT-nodule-CT-patient
    ]

    model, criterion, optimizer, scheduler, class_weights = build_model(args.mode_type, hetero_graph, meta_paths,
                                              in_size=hetero_graph.nodes['patient'].data['features'].shape[1],
                                              loss_type=args.loss_type)
    model = model.to(device)

    if args.resume != '':
        print(f'\nLoad model params from {args.resume}')

        pretrained_dict = torch.load(args.resume)
        model_dict = model.state_dict()

        # 1). Filter matching parameters
        matched_params = {}
        for k, v in pretrained_dict.items():
            if k in model_dict and v.shape == model_dict[k].shape:
                matched_params[k] = v
            else:
                print(f"Skipping mismatched parameter: {k} (shape {v.shape} != {model_dict.get(k, 'None')})")

        # 2). Update model parameters
        model_dict.update(matched_params)
        model.load_state_dict(model_dict, strict=False)

    if args.only_eval:
        test_loss, test_acc, test_precision, test_recall, test_spec, test_f1, test_auc, test_cm = evaluate(
            model, hetero_graph, 'test_mask', criterion, device,
            plot_cm=args.plot_cm, class_names=class_names)

        print(f'\n{fold_num} Test Results:')
        print(f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}')
        print(f'Test Precision: {test_precision:.4f} | Test Recall: {test_recall:.4f} | Test Specificity: {test_spec:.4f}')
        print(f'Test F1: {test_f1:.4f} | Test AUC: {test_auc:.4f}')

        return test_loss, test_acc, test_precision, test_recall, test_spec, test_f1, test_auc, test_cm

    elif args.if_train:
        print("Start training")
        start_time = time.time()
        saved_param_path = args.output_path+args.output_model_name+'_'+fold_num+'_best.pt'

        # ----- For Epoch
        best_val_loss = float('inf')
        counter = 0

        current_fold_loss = {'epoch': [], 'train_loss': [], 'val_loss': []}
        for epoch in range(args.epoch):

            # Train
            if args.augmentation:
                print('Use BAT ...')
                bat_augmenter = HeteroBatAugmenter(
                    mode="bat1",
                    target_ntype="patient",
                    require_train_mask=False,
                    meta_paths=meta_paths,
                    class_weights=class_weights
                )
                bat_augmenter.init_with_data(hetero_graph)
                # Create wrapper
                augmenter_wrapper = BATAugmenterWrapper(model=model,
                                                        augmenter=bat_augmenter,
                                                        target_ntype='patient')
                # Special training
                train_loss, train_acc, aug_info = train_with_bat(
                    model=model,
                    graph=hetero_graph,
                    criterion=criterion,
                    optimizer=optimizer,
                    device=device,
                    augmenter_wrapper=augmenter_wrapper,
                    use_aug_prob=args.use_aug_prob # 70% probability to use augmentation
                )
            elif args.if_GraphSMOTE:
                print('Use GraphSMOTE ...')
                graphsmote = GraphSMOTE(
                    target_ntype='patient',
                    ratio=args.GraphSMOTE_ratio,
                    k_neighbors=5
                )

                # Special training
                train_loss, train_acc, aug_info = train_with_GraphSMOTE(
                    model=model,
                    graph=hetero_graph,
                    criterion=criterion,
                    optimizer=optimizer,
                    graphsmote=graphsmote,
                    use_smote_prob=args.GraphSMOTE_ratio,
                    device = device
                )

            else:
                train_loss, train_acc = train_one_epoch(model, hetero_graph, criterion, optimizer, device)

            # Val
            val_loss, val_acc, val_precision, val_recall, val_spec, val_f1, val_auc, cm = evaluate(
                model, hetero_graph,'val_mask', criterion,device,
                plot_cm=args.plot_cm, class_names=class_names,
            )

            # scheduler.step(val_loss) # wxw

            # Record loss of current fold
            current_fold_loss['epoch'].append(epoch + 1)
            current_fold_loss['train_loss'].append(train_loss)
            current_fold_loss['val_loss'].append(val_loss)

            # Print
            print(f'Fold {fold_num}:  Epoch {epoch + 1:03d}:')
            print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}')
            print(f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}')
            print(f'Val Precision: {val_precision:.4f} | Val Recall: {val_recall:.4f} | Val Specificity: {val_spec:.4f}')
            print(f'Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}')


            # Judge Best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                counter = 0
                torch.save(model.state_dict(), saved_param_path )
                print('Best model saved!')
            else:
                counter += 1
                print('Not optimal, Counter: ', counter)
                if counter >= args.patience:  # Stop early when loss increases consecutively
                    print(f'Early stopping at epoch {epoch + 1}')

                    if args.early_stop:
                        break
            print('-' * 50,'\n')

        end_time = time.time()
        total_time = end_time - start_time  # Calculate total time
        format_time = timedelta(seconds = total_time)


        # 5. Test
        print(f'\nLoad model params from {saved_param_path}')

        test_model, _, _, _, _= build_model(args.mode_type, hetero_graph, meta_paths,
                                              in_size=hetero_graph.nodes['patient'].data['features'].shape[1],
                                              loss_type=args.loss_type)

        test_model = test_model.to(device)
        test_model.load_state_dict(torch.load(saved_param_path))

        test_loss, test_acc, test_precision, test_recall, test_spec, test_f1, test_auc, test_cm = evaluate(
            test_model, hetero_graph, 'test_mask', criterion, device,
            plot_cm=args.plot_cm, class_names=class_names)

        print(f'\n{fold_num} Test Results:')
        # Print confusion matrix
        print("\nTest Confusion Matrix:")
        print(test_cm)
        print(f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}')
        print(f'Test Precision: {test_precision:.4f} | Test Recall: {test_recall:.4f} | Test Specificity: {test_spec:.4f}')
        print(f'Test F1: {test_f1:.4f} | Test AUC: {test_auc:.4f}')
        print(f"Total training time: {format_time} \n\n")

        return test_loss, test_acc, test_precision, test_recall, test_spec, test_f1, test_auc, test_cm, current_fold_loss

    else:
        print(f'【Error!】 Unrecognizable parameter MODEL_TYPE： {args.model_type}')
        return


if __name__ == "__main__":
    args = parse_args()
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # -------1 Load Data
    # Graph
    hetero_graph = torch.load('merged_hetero_graph.pt').to(device) # wxw_merged
    # K-Fold indices of Patients
    k_fold_indices = joblib.load('CV_Splits.joblib')

    # -------2 Prepare for training
    patient_indices = hetero_graph.nodes('patient')
    metrics = ['Fold', 'Test_Acc', 'Test_Precision', 'Test_Recall', 'Test_Specificity', 'Test_F1', 'Test_AUC']
    results = {m: [] for m in metrics}
    all_folds_loss_history = {}

    # ----- 4 K-Fold
    for fold_num in k_fold_indices.keys():  # k_fold_indices.keys()  ['fold_0']
        if args.only_eval:
            # Define load path
            args.resume = args.output_path+args.output_model_name+'_'+fold_num+'_best.pt'

            test_loss, test_acc, test_precision, test_recall, test_spec, test_f1, test_auc, test_cm\
                = main(args, fold_num)

            results['Fold'].append(fold_num)
            results['Test_Acc'].append(test_acc)
            results['Test_Precision'].append(test_precision)
            results['Test_Recall'].append(test_recall)
            results['Test_Specificity'].append(test_spec)
            results['Test_F1'].append(test_f1)
            results['Test_AUC'].append(test_auc)

        elif args.if_train:
            test_loss, test_acc, test_precision, test_recall, test_spec, test_f1, test_auc, test_cm, current_fold_loss\
                = main(args, fold_num)

            results['Fold'].append(fold_num)
            results['Test_Acc'].append(test_acc)
            results['Test_Precision'].append(test_precision)
            results['Test_Recall'].append(test_recall)
            results['Test_Specificity'].append(test_spec)
            results['Test_F1'].append(test_f1)
            results['Test_AUC'].append(test_auc)

            # Add current fold loss history to total dictionary
            all_folds_loss_history[fold_num] = current_fold_loss

        # break # Interrupt for testing

    print(results)
    print(np.mean(results['Test_AUC']))
    if not args.only_eval:
        save_training_loss(all_folds_loss_history, f'{args.output_path}{args.output_model_name}_training_loss_history.xlsx')

    if args.save_test_results:
        save_test_results(results, f'{args.output_path}{args.output_model_name}_results.xlsx')
