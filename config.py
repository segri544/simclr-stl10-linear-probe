# --- General Configuration ---
DATASET_ROOT = './data'
DEVICE = 'cuda' # or 'cpu'
NUM_WORKERS = 0
SEED = 42

# --- SimCLR Pretraining Hyperparameters ---
SSL_EPOCHS = 25 
SSL_BATCH_SIZE = 64 # Aim for 64 or higher if GPU allows
SSL_LR = 1e-3
TEMP = 0.15 # Temperature for NT-Xent loss (crucial hyperparameter)
PROJECTION_DIM = 128 # Output size of the projection head

# --- Linear Evaluation & Supervised Training Hyperparameters ---
EVAL_EPOCHS = 50
EVAL_BATCH_SIZE = 128
EVAL_LR = 3e-4