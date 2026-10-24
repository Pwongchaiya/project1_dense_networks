RANDOM_SEED = 42
EPOCH_CAP = 50
EARLY_STOPPING_PATIENCE = 3
VALIDATION_SPLIT = 0.2
DROPOUT_RATE = 0.3
BATCH_SIZE = 256
OPTIMIZER_NAME = 'adam'
LOSS_FUNCTION_NAME = 'sparse_categorical_crossentropy'
METRIC_NAMES = ('accuracy',)
ACTIVATION_FUNCTIONS = ['relu', 'tanh', 'sigmoid']
ACTIVATION_DISPLAY_NAMES = {'relu': 'ReLU', 'tanh': 'Tanh', 'sigmoid': 'Sigmoid'}

TEMPLATE_HIDDEN_LAYER_SIZES = {
    "shallow": (128, 64),
    "deep": (256, 128, 64),
}

FASHION_MNIST_CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

PIXEL_MAX_VALUE = 255.0

