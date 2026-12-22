## Clean test images (mean ± std over the seeds)

| Model | Internal bal. acc. | Internal AUC | External bal. acc. | External AUC |
|---|---|---|---|---|
| small_cnn | 0.915 ± 0.011 | 0.964 ± 0.004 | 0.665 ± 0.026 | 0.759 ± 0.018 |
| small_cnn_aug | 0.864 ± 0.009 | 0.940 ± 0.006 | 0.633 ± 0.027 | 0.723 ± 0.029 |
| resnet18 | 0.924 ± 0.003 | 0.981 ± 0.002 | 0.617 ± 0.018 | 0.788 ± 0.007 |
| resnet18_aug | 0.924 ± 0.009 | 0.978 ± 0.002 | 0.647 ± 0.039 | 0.859 ± 0.009 |
| k-NN k=5 | 0.715 ± 0.000 | 0.783 ± 0.000 | 0.482 ± 0.000 | 0.450 ± 0.000 |
| logistic regression | 0.772 ± 0.012 | 0.839 ± 0.003 | 0.485 ± 0.004 | 0.390 ± 0.003 |

## Robustness: balanced accuracy on the internal test set (mean over the seeds)

| Model | clean | noise 0.05 | noise 0.1 | noise 0.2 | blur 3 | blur 5 | blur 7 | contrast 0.5 |
|---|---|---|---|---|---|---|---|---|
| small_cnn | 0.915 | 0.500 | 0.500 | 0.500 | 0.779 | 0.512 | 0.500 | 0.847 |
| small_cnn_aug | 0.864 | 0.849 | 0.857 | 0.766 | 0.838 | 0.768 | 0.643 | 0.717 |
| resnet18 | 0.924 | 0.505 | 0.500 | 0.500 | 0.841 | 0.690 | 0.551 | 0.741 |
| resnet18_aug | 0.924 | 0.930 | 0.915 | 0.816 | 0.921 | 0.912 | 0.900 | 0.890 |
| k-NN k=5 | 0.715 | 0.717 | 0.699 | 0.500 | 0.715 | 0.709 | 0.709 | 0.537 |
| logistic regression | 0.772 | 0.767 | 0.771 | 0.760 | 0.777 | 0.773 | 0.773 | 0.766 |

## Hypothesis check (drop = clean - degraded balanced accuracy, internal test set)

| Pair | Degradations | Drop normal | Drop augmented | Difference (points) | ≥ 5 points? |
|---|---|---|---|---|---|
| small_cnn vs small_cnn_aug | noise + blur (seen) | 36.7 ± 1.8 | 7.8 ± 2.2 | 28.9 | yes |
| small_cnn vs small_cnn_aug | contrast (unseen) | 6.8 ± 5.7 | 14.8 ± 7.1 | -8.0 | no |
| resnet18 vs resnet18_aug | noise + blur (seen) | 32.6 ± 1.3 | 2.5 ± 1.6 | 30.1 | yes |
| resnet18 vs resnet18_aug | contrast (unseen) | 18.2 ± 10.2 | 3.4 ± 2.6 | 14.8 | yes |
