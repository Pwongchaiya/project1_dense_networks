# data/

This folder holds every dataset file the project uses. Nothing needs to be placed here by hand.

The first cell of `project1_dense_networks.ipynb` sets Keras' cache directory (`KERAS_HOME`) to `data/keras/`, so the first run of the notebook downloads both datasets into this folder:

| Dataset | Downloaded from | Location after the first run | Size |
|---|---|---|---|
| Fashion MNIST | Keras (`keras.datasets.fashion_mnist`) | `data/keras/datasets/fashion-mnist/` | about 30 MB |
| CIFAR-10 | Keras (`keras.datasets.cifar10`) | `data/keras/datasets/cifar-10-batches-py-target/` | about 170 MB compressed, 180 MB extracted |

Later runs reuse the cached files and work offline. Everything in this folder except this README is excluded from Git by `.gitignore`, because the files are large and can always be downloaded again.
