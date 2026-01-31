# ===============================
# 1. KÜTÜPHANELER
# ===============================
import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, BatchNormalization, Input
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import VGG16, ResNet50

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder


# ===============================
# 2. SABİT DEĞERLER
# ===============================
IMG_SIZE_DL = (224, 224)
IMG_SIZE_ML = (64, 64)
BATCH_SIZE = 32
EPOCHS = 10

TRAIN_DIR = "fruits/train"
TEST_DIR  = "fruits/test"


# ===============================
# 3. DATA AUGMENTATION (DL)
# ===============================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE_DL,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE_DL,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

NUM_CLASSES = train_gen.num_classes


# ===============================
# 4. CNN MODELİ
# ===============================
def create_cnn():
    model = Sequential([
        Input(shape=(224, 224, 3)),
        Conv2D(32, (3,3), activation="relu"),
        MaxPooling2D(),
        BatchNormalization(),

        Conv2D(64, (3,3), activation="relu"),
        MaxPooling2D(),
        BatchNormalization(),

        Conv2D(128, (3,3), activation="relu"),
        MaxPooling2D(),

        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ===============================
# 5. VGG16 MODELİ
# ===============================
def create_vgg16():
    base = VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3))
    base.trainable = False

    x = Flatten()(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    output = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=output)
    model.compile(
        optimizer=Adam(0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ===============================
# 6. RESNET50 MODELİ
# ===============================
def create_resnet50():
    base = ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3))
    base.trainable = False

    x = Flatten()(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    output = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=output)
    model.compile(
        optimizer=Adam(0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ===============================
# 7. DL MODELLERİNİN EĞİTİMİ
# ===============================
dl_models = {
    "CNN": create_cnn(),
    "VGG16": create_vgg16(),
    "ResNet50": create_resnet50()
}

dl_histories = {}

for name, model in dl_models.items():
    print(f"\n===== {name} EĞİTİLİYOR =====")
    history = model.fit(
        train_gen,
        validation_data=test_gen,
        epochs=EPOCHS,
        verbose=1
    )
    dl_histories[name] = history.history


# ===============================
# 8. SVM & KNN İÇİN VERİ HAZIRLAMA
# ===============================
def load_ml_data(folder):
    X, y = [], []
    for label in os.listdir(folder):
        path = os.path.join(folder, label)
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path)
            image = cv2.resize(image, IMG_SIZE_ML)
            image = image.flatten()
            X.append(image)
            y.append(label)
    return np.array(X), np.array(y)

X_train, y_train = load_ml_data(TRAIN_DIR)
X_test, y_test   = load_ml_data(TEST_DIR)

encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train)
y_test  = encoder.transform(y_test)


# ===============================
# 9. SVM MODELİ
# ===============================
svm = SVC(kernel="linear")
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)


# ===============================
# 10. KNN MODELİ
# ===============================
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)


# ===============================
# 11. SONUÇLAR
# ===============================
print("\n===== MODEL PERFORMANSLARI =====")
print(f"SVM Accuracy:  {svm_acc:.4f}")
print(f"KNN Accuracy:  {knn_acc:.4f}")
print("CNN / VGG16 / ResNet50 sonuçları grafik üzerinden karşılaştırılmıştır.")


# ===============================
# 12. VALIDATION ACCURACY GRAFİĞİ
# ===============================
plt.figure(figsize=(10,6))
for name in dl_histories:
    plt.plot(dl_histories[name]["val_accuracy"], label=name)

plt.title("Derin Öğrenme Modelleri Validation Accuracy Karşılaştırması")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()
