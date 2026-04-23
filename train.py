"""
Scanova — Chest X-Ray Pneumonia Detection
VGG16 Transfer Learning with:
  • Bottleneck Feature Extraction (FIXED: includes GAP)
  • Batch Normalization
  • Fine-tuning (last VGG16 block)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D,
    BatchNormalization, Input, Activation
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ─────────────────────────────────────────────
# CONFIG — update DATA_DIR if your data is elsewhere
# ─────────────────────────────────────────────
DATA_DIR    = "chest_xray"          # folder containing train/ val/ test/
TRAIN_DIR   = os.path.join(DATA_DIR, "train")
VAL_DIR     = os.path.join(DATA_DIR, "val")
TEST_DIR    = os.path.join(DATA_DIR, "test")

IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS_HEAD = 20
EPOCHS_FT   = 10
LR          = 1e-4
MODEL_PATH  = "model/pneumonia_model.h5"

os.makedirs("model", exist_ok=True)
os.makedirs("static/plots", exist_ok=True)

# ─────────────────────────────────────────────
# SANITY CHECK — make sure data folders exist
# ─────────────────────────────────────────────
def check_data():
    required = [
        os.path.join(TRAIN_DIR, "NORMAL"),
        os.path.join(TRAIN_DIR, "PNEUMONIA"),
        os.path.join(VAL_DIR,   "NORMAL"),
        os.path.join(VAL_DIR,   "PNEUMONIA"),
        os.path.join(TEST_DIR,  "NORMAL"),
        os.path.join(TEST_DIR,  "PNEUMONIA"),
    ]
    missing = [p for p in required if not os.path.isdir(p)]
    if missing:
        print("\n❌  Missing data folders:")
        for m in missing:
            print(f"     {m}")
        print(f"\n   Make sure your chest_xray folder is inside: {os.path.abspath('.')}")
        print("   Expected structure:")
        print("     chest_xray/train/NORMAL/")
        print("     chest_xray/train/PNEUMONIA/")
        print("     chest_xray/val/NORMAL/")
        print("     chest_xray/val/PNEUMONIA/")
        print("     chest_xray/test/NORMAL/")
        print("     chest_xray/test/PNEUMONIA/")
        exit(1)

    for split in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        n = sum(len(os.listdir(os.path.join(split, c))) for c in ["NORMAL", "PNEUMONIA"])
        print(f"   {os.path.basename(split):6s}: {n} images")

# ─────────────────────────────────────────────
# DATA GENERATORS
# ─────────────────────────────────────────────
def build_generators():
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    base_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='binary', color_mode='rgb'
    )
    val_gen = base_datagen.flow_from_directory(
        VAL_DIR, target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='binary',
        color_mode='rgb', shuffle=False
    )
    test_gen = base_datagen.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='binary',
        color_mode='rgb', shuffle=False
    )
    return train_gen, val_gen, test_gen


# ─────────────────────────────────────────────
# BOTTLENECK FEATURE EXTRACTION
# FIX: base extractor now includes GlobalAveragePooling2D
# so features are shape (N, 512) not (N, 7, 7, 512)
# ─────────────────────────────────────────────
def build_base_extractor():
    """VGG16 + GAP — outputs flat (512,) vectors per image."""
    base_vgg = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    for layer in base_vgg.layers:
        layer.trainable = False

    inp = Input(shape=(224, 224, 3))
    x   = base_vgg(inp, training=False)
    x   = GlobalAveragePooling2D()(x)
    return Model(inp, x, name="base_extractor")


def extract_bottleneck_features(generator, base_model, name: str):
    cache_path = f"model/bottleneck_{name}.npz"

    # Delete stale cache if shape is wrong
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        if d['features'].ndim != 2:
            print(f"   ⚠  Stale cache detected (shape {d['features'].shape}), regenerating...")
            os.remove(cache_path)
        else:
            print(f"   ✓ Bottleneck cache found: {cache_path}  shape: {d['features'].shape}")
            return d['features'], d['labels']

    print(f"   → Extracting bottleneck features: [{name}] ...")
    features, labels = [], []
    steps = len(generator)
    generator.reset()

    for i, (imgs, lbls) in enumerate(generator):
        feats = base_model.predict(imgs, verbose=0)
        features.append(feats)
        labels.append(lbls)
        if i + 1 >= steps:
            break
        if (i + 1) % 20 == 0:
            print(f"     {i+1}/{steps} batches done")

    features = np.vstack(features)
    labels   = np.concatenate(labels)
    np.savez_compressed(cache_path, features=features, labels=labels)
    print(f"   ✓ Saved → {cache_path}  shape: {features.shape}")
    return features, labels


# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────
def build_head_only(input_shape):
    """
    Dense head trained on flat bottleneck features (Phase 1).
    input_shape should be (512,) after GAP.
    """
    model = Sequential([
        Input(shape=input_shape),

        Dense(512),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),

        Dense(256),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.4),

        Dense(128, activation='relu'),
        Dropout(0.3),

        Dense(1, activation='sigmoid')
    ], name="scanova_head")

    model.compile(
        optimizer=Adam(LR),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return model


def build_full_model():
    """
    Full end-to-end model for fine-tuning (Phase 2).
    VGG16 base (last block unfrozen) + head with BatchNorm.
    """
    base = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    for layer in base.layers:
        layer.trainable = False

    x = base.output
    x = GlobalAveragePooling2D(name="gap")(x)

    x = Dense(512, name="dense_512")(x)
    x = BatchNormalization(name="bn_512")(x)
    x = Activation('relu')(x)
    x = Dropout(0.5)(x)

    x = Dense(256, name="dense_256")(x)
    x = BatchNormalization(name="bn_256")(x)
    x = Activation('relu')(x)
    x = Dropout(0.4)(x)

    x = Dense(128, activation='relu', name="dense_128")(x)
    x = Dropout(0.3)(x)

    output = Dense(1, activation='sigmoid', name="output")(x)
    model  = Model(inputs=base.input, outputs=output)

    model.compile(
        optimizer=Adam(LR / 10),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    return model, base


# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
def train():
    print("\n🔬 Scanova — Training Pipeline")
    print("=" * 45)

    print("\n[0/4] Checking data folders ...")
    check_data()

    print("\n[1/4] Building data generators ...")
    train_gen, val_gen, test_gen = build_generators()
    print(f"   Train : {train_gen.samples} | Val : {val_gen.samples} | Test : {test_gen.samples}")

    # Build base extractor (VGG16 + GAP) — frozen
    print("\n[2/4] Extracting bottleneck features ...")
    base_extractor = build_base_extractor()
    print(f"   Base extractor output shape: {base_extractor.output_shape}")

    train_feats, train_labels = extract_bottleneck_features(train_gen, base_extractor, "train")
    val_feats,   val_labels   = extract_bottleneck_features(val_gen,   base_extractor, "val")

    print(f"\n   Feature shapes — train: {train_feats.shape}, val: {val_feats.shape}")

    # Phase 1: train head on bottleneck features
    print("\n[3/4] Phase 1 — Head Training on Bottleneck Features ...")
    head = build_head_only(input_shape=train_feats.shape[1:])
    head.summary()

    h1 = head.fit(
        train_feats, train_labels,
        validation_data=(val_feats, val_labels),
        epochs=EPOCHS_HEAD, batch_size=64,
        callbacks=[
            ModelCheckpoint("model/head_best.h5", monitor='val_auc', mode='max',
                            save_best_only=True, verbose=1),
            EarlyStopping(monitor='val_loss', patience=5,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1)
        ]
    )
    print("   ✓ Head training complete")

    # Phase 2: fine-tune full model (last VGG16 block unfrozen)
    print("\n[4/4] Phase 2 — Fine-tuning (last VGG16 block + head) ...")
    full_model, _ = build_full_model()

    # Unfreeze last VGG16 block
    for layer in full_model.layers:
        if layer.name.startswith("block5"):
            layer.trainable = True

    full_model.compile(
        optimizer=Adam(LR / 10),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )

    h2 = full_model.fit(
        train_gen, epochs=EPOCHS_FT,
        validation_data=val_gen,
        callbacks=[
            ModelCheckpoint(MODEL_PATH, monitor='val_auc', mode='max',
                            save_best_only=True, verbose=1),
            EarlyStopping(monitor='val_loss', patience=5,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1)
        ]
    )
    print(f"   ✓ Final model saved → {MODEL_PATH}")

    # ── Evaluation ──
    print("\n📊 Test Set Evaluation ...")
    full_model.load_weights(MODEL_PATH)
    results = full_model.evaluate(test_gen, verbose=1)
    for n, v in zip(full_model.metrics_names, results):
        print(f"   {n:12s}: {v:.4f}")

    preds = (full_model.predict(test_gen) > 0.5).astype(int).flatten()
    true  = test_gen.classes
    print("\n📋 Classification Report:")
    print(classification_report(true, preds, target_names=['NORMAL', 'PNEUMONIA']))

    # Confusion matrix
    cm = confusion_matrix(true, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
                xticklabels=['NORMAL', 'PNEUMONIA'],
                yticklabels=['NORMAL', 'PNEUMONIA'])
    plt.title('Scanova — Confusion Matrix')
    plt.ylabel('Actual'); plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('static/plots/confusion_matrix.png', dpi=150)
    plt.close()

    plot_history(h1, h2)
    print("\n✅ Training complete! Run:  python app.py")


def plot_history(h1, h2):
    acc   = h1.history.get('accuracy', [])    + h2.history.get('accuracy', [])
    val   = h1.history.get('val_accuracy', []) + h2.history.get('val_accuracy', [])
    loss  = h1.history.get('loss', [])         + h2.history.get('loss', [])
    vloss = h1.history.get('val_loss', [])     + h2.history.get('val_loss', [])

    phase1_end = len(h1.history.get('accuracy', []))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].axvline(phase1_end - 1, color='gray', linestyle='--', alpha=0.5, label='Fine-tune start')
    axes[0].plot(acc,  label='Train'); axes[0].plot(val,   label='Validation')
    axes[0].set_title('Accuracy'); axes[0].legend(); axes[0].set_xlabel('Epoch')

    axes[1].axvline(phase1_end - 1, color='gray', linestyle='--', alpha=0.5, label='Fine-tune start')
    axes[1].plot(loss, label='Train'); axes[1].plot(vloss, label='Validation')
    axes[1].set_title('Loss'); axes[1].legend(); axes[1].set_xlabel('Epoch')

    fig.suptitle('Scanova — Training History', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('static/plots/training_curves.png', dpi=150)
    plt.close()


if __name__ == "__main__":
    train()
