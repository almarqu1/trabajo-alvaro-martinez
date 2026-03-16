# Apuntes Practicos - Redes Neuronales y Deep Learning

---

## 1. Capas de Keras y sus argumentos

### Dense (capa totalmente conectada)

```python
Dense(units, activation, kernel_regularizer)
```

| Argumento | Que es | Ejemplo |
|-----------|--------|---------|
| `units` | Numero de neuronas | `128` |
| `activation` | Funcion de activacion | `"relu"`, `"softmax"`, `"sigmoid"` |
| `kernel_regularizer` | Regularizacion de pesos | `regularizers.l2(1e-4)` |
| `input_shape` | Solo en la primera capa | `input_shape=(784,)` |

```python
Dense(128, activation="relu")                # capa oculta tipica
Dense(10, activation="softmax")              # salida multiclase
Dense(1, activation="sigmoid")               # salida binaria
Dense(1)                                      # salida regresion (lineal)
Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4))
```

### Conv2D (convolucion 2D)

```python
Conv2D(filters, kernel_size, activation, padding, input_shape)
```

| Argumento | Que es | Ejemplo |
|-----------|--------|---------|
| `filters` | Numero de filtros/kernels | `32`, `64`, `128` |
| `kernel_size` | Tamano del filtro | `(3,3)` o `3` |
| `activation` | Funcion de activacion | `"relu"` |
| `padding` | Relleno de bordes | `"same"` (mantiene tamano) o `"valid"` (reduce) |
| `input_shape` | Solo primera capa | `(28,28,1)`, `(32,32,3)` |

```python
Conv2D(32, (3,3), activation="relu", padding="same", input_shape=(32,32,3))
Conv2D(64, (3,3), activation="relu", padding="same")
Conv2D(64, kernel_size=3, activation='relu')
```

### MaxPooling2D

```python
MaxPooling2D(pool_size)
```

Reduce las dimensiones espaciales a la mitad (por defecto). Toma el maximo de cada ventana.

```python
MaxPooling2D((2,2))    # reduce de 28x28 a 14x14
MaxPooling2D(pool_size=2)
```

### GlobalAveragePooling2D

```python
GlobalAveragePooling2D()   # sin argumentos
```

Calcula la media de cada feature map entero. Reemplaza a `Flatten()` en CNNs modernas (mejor generalizacion, menos parametros). Convierte `(batch, H, W, filters)` -> `(batch, filters)`.

### Flatten

```python
Flatten()   # sin argumentos
```

Aplana la entrada a 1D. Convierte `(batch, H, W, C)` -> `(batch, H*W*C)`.

### Dropout

```python
Dropout(rate)
```

Desactiva aleatoriamente un porcentaje de neuronas durante el entrenamiento (regularizacion).

```python
Dropout(0.25)   # tipico tras bloques Conv
Dropout(0.3)    # moderado tras Dense
Dropout(0.5)    # agresivo tras Dense
```

**Solo se aplica durante entrenamiento**, no en prediccion.

### BatchNormalization

```python
BatchNormalization()   # sin argumentos necesarios
```

Normaliza las activaciones de la capa anterior (media 0, varianza 1). Estabiliza y acelera el entrenamiento. Patron tipico:

```python
Dense(256, activation='relu')
BatchNormalization()
Dropout(0.4)
```

### Embedding (para NLP)

```python
Embedding(input_dim, output_dim, input_shape, mask_zero)
```

| Argumento | Que es | Ejemplo |
|-----------|--------|---------|
| `input_dim` | Tamano del vocabulario | `10000` |
| `output_dim` | Dimension del embedding | `64` |
| `mask_zero` | Ignorar posiciones con padding (0) | `True` |

```python
Embedding(input_dim=10000, output_dim=64, input_shape=[None], mask_zero=True)
```

### LSTM

```python
LSTM(units, return_sequences, dropout, recurrent_dropout)
```

| Argumento | Que es | Ejemplo |
|-----------|--------|---------|
| `units` | Numero de unidades | `64` |
| `return_sequences` | `True`: salida en cada timestep (para apilar LSTMs). `False`: solo ultimo (default) | `False` |
| `dropout` | Dropout en entrada | `0.2` |
| `recurrent_dropout` | Dropout en estado recurrente | `0.2` |

```python
LSTM(64)
LSTM(64, return_sequences=False, dropout=0.2, recurrent_dropout=0.2)
```

### Input (API funcional)

```python
keras.Input(shape=(32, 32, 3), name="image")
keras.Input(shape=(8,), name="tabular")
```

### Concatenate (API funcional, para fusionar ramas)

```python
layers.Concatenate(name="fusion")([rama1, rama2])
```

---

## 2. Compilacion del modelo

```python
model.compile(optimizer, loss, metrics)
```

### Que loss usar segun el problema

| Problema | Loss | Activacion salida | Labels |
|----------|------|-------------------|--------|
| Multiclase (labels enteros) | `"sparse_categorical_crossentropy"` | `"softmax"` | `[0, 3, 7, ...]` |
| Multiclase (labels one-hot) | `"categorical_crossentropy"` | `"softmax"` | `[[1,0,0], [0,1,0], ...]` |
| Binario | `"binary_crossentropy"` | `"sigmoid"` | `[0, 1, 1, 0, ...]` |
| Regresion | `"mean_squared_error"` | Ninguna (lineal) | Valores continuos |

**REGLA CLAVE**: `sparse_categorical_crossentropy` = labels enteros. `categorical_crossentropy` = labels one-hot.

### Optimizadores

```python
optimizer="adam"                                        # por defecto, va bien casi siempre
optimizer=keras.optimizers.Adam(learning_rate=1e-3)     # con lr explicito
optimizer=keras.optimizers.Adam(learning_rate=1e-5)     # para fine-tuning
optimizer=keras.optimizers.SGD(learning_rate=1e-5, momentum=0.9)
```

### Ejemplos completos

```python
# Multiclase con labels enteros
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# Multiclase con labels one-hot
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])

# Binario
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Regresion
model.compile(loss="mean_squared_error", optimizer="adam")

# Multi-output (API funcional)
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss={"class": "sparse_categorical_crossentropy", "vehicle": "binary_crossentropy"},
    metrics={"class": ["accuracy"], "vehicle": ["accuracy"]},
    loss_weights={"class": 1.0, "vehicle": 0.5}
)
```

---

## 3. Entrenamiento (model.fit)

```python
model.fit(X_train, y_train, epochs, batch_size, validation_split,
          validation_data, callbacks, class_weight, verbose)
```

| Argumento | Que es | Ejemplo |
|-----------|--------|---------|
| `epochs` | Numero de pasadas por el dataset completo | `20` |
| `batch_size` | Muestras por actualizacion de pesos | `32`, `64`, `128` |
| `validation_split` | Fraccion del train para validacion (auto) | `0.1` |
| `validation_data` | Datos de validacion explicitos | `(X_val, y_val)` |
| `callbacks` | Lista de callbacks | `[early_stop, reduce_lr]` |
| `class_weight` | Pesos por clase (datos desbalanceados) | `{0: 1.2, 1: 0.8}` |
| `verbose` | 0=silencio, 1=barra, 2=una linea por epoch | `1` |

```python
# Basico
model.fit(X_train, y_train, epochs=10)

# Con validation split automatico
model.fit(X_train, y_train, batch_size=128, epochs=20, validation_split=0.1)

# Con datos de validacion explicitos + callbacks
model.fit(X_train, y_train, epochs=50, batch_size=32,
          validation_data=(X_val, y_val),
          callbacks=[early_stop, reduce_lr])

# Con generadores (imagenes desde directorio)
model.fit(train_gen, validation_data=val_gen, epochs=15, callbacks=callbacks)

# Con class_weight (datos desbalanceados)
model.fit(train_gen, validation_data=val_gen, epochs=15,
          callbacks=callbacks, class_weight=class_weights)

# Con inputs nombrados (API funcional)
model.fit({"image": x_tr, "tabular": tab_tr}, y_tr,
          validation_data=({"image": x_va, "tabular": tab_va}, y_va),
          epochs=10, batch_size=64)
```

---

## 4. Callbacks

### EarlyStopping

Para el entrenamiento cuando la metrica monitoreada deja de mejorar.

```python
EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
```

| Argumento | Que es |
|-----------|--------|
| `monitor` | Metrica a vigilar (`'val_loss'`, `'val_accuracy'`) |
| `patience` | Epocas sin mejora antes de parar |
| `restore_best_weights` | `True` = restaura los pesos de la mejor epoca |

### ReduceLROnPlateau

Reduce el learning rate cuando la metrica se estanca.

```python
ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
```

| Argumento | Que es |
|-----------|--------|
| `factor` | Multiplica el lr por este valor (0.5 = lo divide entre 2) |
| `patience` | Epocas sin mejora antes de reducir |
| `min_lr` | Learning rate minimo |

### ModelCheckpoint

Guarda el modelo (o solo los mejores pesos) durante el entrenamiento.

```python
ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
```

### Combinacion tipica

```python
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6),
    ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True),
]
```

---

## 5. Preprocesado de datos

### Imagenes

```python
# Normalizar [0,255] -> [0,1]
X_train = X_train.astype("float32") / 255.0

# Reshape para CNN: anadir canal
X_train = X_train.reshape(-1, 28, 28, 1)   # grayscale: 1 canal
# RGB ya tiene 3 canales: (N, 32, 32, 3)

# Reshape para MLP: aplanar
X_train = X_train.reshape(-1, 28*28)
```

### Labels

```python
# One-hot encoding (para categorical_crossentropy)
from tensorflow.keras.utils import to_categorical
y_train = to_categorical(y_train)   # [3] -> [0,0,0,1,0,0,0,0,0,0]

# Si usas sparse_categorical_crossentropy NO hace falta one-hot
```

### Datos tabulares

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit + transform en TRAIN
X_test = scaler.transform(X_test)          # solo transform en TEST (nunca fit)
```

### Train/test split

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

### Class weights (datos desbalanceados)

```python
from sklearn.utils.class_weight import compute_class_weight
class_weights_array = compute_class_weight('balanced', classes=np.arange(N_CLASSES), y=labels)
class_weights = dict(enumerate(class_weights_array))
# Luego: model.fit(..., class_weight=class_weights)
```

### Texto (NLP)

```python
# Tokenizacion + padding para LSTM
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

tokenizer = Tokenizer(num_words=10000)       # max 10k palabras
tokenizer.fit_on_texts(train_texts)           # aprender vocabulario
sequences = tokenizer.texts_to_sequences(texts)  # texto -> secuencia de enteros
X = pad_sequences(sequences, padding='post')      # rellenar hasta misma longitud
```

```python
# Vectorizacion (alternativa mas simple, para MLP/regresion logistica)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

cv = CountVectorizer(binary=True)
X_train = cv.fit_transform(train_texts)

tfidf = TfidfVectorizer()
X_train = tfidf.fit_transform(train_texts)
```

---

## 6. Arquitecturas de modelos (ejemplos completos)

### MLP para clasificacion (FashionMNIST)

```python
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(10, activation='softmax')
])
```

### CNN simple (CIFAR10)

```python
model = Sequential([
    Conv2D(32, (3,3), activation="relu", padding="same", input_shape=(32,32,3)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation="relu", padding="same"),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])
```

### CNN con regularizacion (patron repetido Conv-BN-Pool-Drop)

```python
model = Sequential([
    Conv2D(32, (3,3), padding='same', activation='relu', input_shape=(128,128,3)),
    BatchNormalization(),
    Conv2D(32, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.25),
    # Repetir con 64, 128, 256 filtros...
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(12, activation='softmax')
])
```

### MLP para regresion

```python
model = Sequential([
    Dense(100, activation='relu', input_shape=X_train.shape[1:]),
    Dropout(0.3),
    Dense(100, activation='relu'),
    Dropout(0.3),
    Dense(1)   # SIN activacion = salida lineal
])
model.compile(loss="mean_squared_error", optimizer="adam")
```

### LSTM para sentimiento (NLP)

```python
model = Sequential([
    Embedding(input_dim=10000, output_dim=64, input_shape=[None], mask_zero=True),
    LSTM(64, dropout=0.2, recurrent_dropout=0.2),
    Dense(1, activation='sigmoid')
])
model.compile(loss='binary_crossentropy', optimizer=Adam(lr=1e-4), metrics=['accuracy'])
```

### Modelo hibrido multi-input (API funcional)

```python
# Rama imagen
img_in = keras.Input(shape=(32,32,3), name="image")
x = Conv2D(32, 3, padding="same", activation="relu")(img_in)
x = MaxPooling2D()(x)
x = GlobalAveragePooling2D()(x)
img_feat = Dense(64, activation="relu")(x)

# Rama tabular
tab_in = keras.Input(shape=(8,), name="tabular")
tab_feat = Dense(32, activation="relu")(tab_in)

# Fusion
combined = layers.Concatenate()([img_feat, tab_feat])
z = Dense(64, activation="relu")(combined)
out = Dense(10, activation="softmax")(z)

model = keras.Model(inputs=[img_in, tab_in], outputs=out)
```

---

## 7. Transfer Learning

### Paso 1: Cargar modelo pre-entrenado SIN la cabeza

```python
base_model = ResNet50V2(input_shape=(224,224,3), include_top=False, weights='imagenet')
# include_top=False -> quita la capa de clasificacion original
# weights='imagenet' -> pesos pre-entrenados en ImageNet
```

Modelos disponibles: `ResNet50V2`, `VGG16`, `InceptionV3`, `EfficientNetB0`...

### Paso 2 (Fase 1): Congelar backbone, entrenar solo la cabeza nueva

```python
base_model.trainable = False   # CONGELAR todo el backbone

x = GlobalAveragePooling2D()(base_model.output)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
output = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer=Adam(learning_rate=1e-3),   # lr normal
              loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, epochs=15, callbacks=callbacks)
```

### Paso 3 (Fase 2): Fine-tuning - descongelar ultimas capas del backbone

```python
base_model.trainable = True
for layer in base_model.layers[:-50]:   # congelar todo EXCEPTO las ultimas 50
    layer.trainable = False

model.compile(optimizer=Adam(learning_rate=1e-5),   # lr MUY BAJO (÷100)
              loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, epochs=20, callbacks=callbacks)
```

**Regla del lr en fine-tuning**: lr_fase2 = lr_fase1 / 100 (ej: `1e-3` -> `1e-5`)

### Preprocesado para modelos pre-entrenados

```python
# Cada modelo tiene su propia funcion de preprocesado
from tensorflow.keras.applications.resnet_v2 import preprocess_input
# Usarla en el ImageDataGenerator:
ImageDataGenerator(preprocessing_function=preprocess_input)
```

---

## 8. ImageDataGenerator y Data Augmentation

### Generador con augmentation (solo para TRAIN)

```python
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,   # O rescale=1./255
    rotation_range=25,           # rotacion aleatoria hasta 25 grados
    width_shift_range=0.15,      # desplazamiento horizontal (fraccion del ancho)
    height_shift_range=0.15,     # desplazamiento vertical
    shear_range=0.1,             # deformacion
    zoom_range=0.15,             # zoom aleatorio
    horizontal_flip=True,        # volteo horizontal
    vertical_flip=True,          # volteo vertical (solo si tiene sentido)
    brightness_range=[0.8, 1.2], # variacion de brillo
    fill_mode='nearest',         # como rellenar pixeles nuevos
    validation_split=0.2         # auto-split train/val
)
```

### Generador SIN augmentation (para VALIDACION y TEST)

```python
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
# NUNCA aplicar augmentation a validacion/test
```

### flow_from_directory

```python
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,                    # ruta al directorio (subcarpetas = clases)
    target_size=(224, 224),       # redimensionar imagenes
    batch_size=32,
    class_mode='categorical',     # 'categorical', 'binary', o None
    subset='training',            # si usas validation_split
    shuffle=True,
    seed=42
)

val_gen = val_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False                 # NUNCA shufflear validacion
)
```

---

## 9. Evaluacion y predicciones

### Evaluar el modelo

```python
loss, accuracy = model.evaluate(X_test, y_test)
```

### Hacer predicciones

```python
# Multiclase -> sacar la clase con mayor probabilidad
predictions = model.predict(X_test)                # (N, num_classes) probabilidades
predicted_classes = np.argmax(predictions, axis=1)  # -> indices de clase

# Binario (sigmoid) -> umbral 0.5
y_pred = (model.predict(X_test) > 0.5).astype(int).ravel()
```

### Metricas de evaluacion

```python
from sklearn.metrics import confusion_matrix, classification_report, f1_score

# Reporte completo (precision, recall, f1 por clase)
print(classification_report(y_true, y_pred, target_names=class_names))

# Matriz de confusion
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

# F1 score
f1_score(y_true, y_pred, average='weighted')   # ponderado por soporte
f1_score(y_true, y_pred, average='macro')       # media sin ponderar

# Regresion
from sklearn.metrics import r2_score, mean_absolute_percentage_error
r2_score(y_test, y_pred)
```

### Curvas de aprendizaje

```python
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.legend()
# Si val_loss sube mientras train_loss baja -> OVERFITTING
```

---

## 10. Keras vs PyTorch - Diferencias clave

| Aspecto | Keras | PyTorch |
|---------|-------|---------|
| Capa salida | `Dense(10, activation='softmax')` | `nn.Linear(128, 10)` (logits crudos, SIN softmax) |
| Loss multiclase | `sparse_categorical_crossentropy` | `nn.CrossEntropyLoss()` (incluye softmax internamente) |
| Entrenamiento | `model.fit(X, y, epochs=20)` | Loop manual: forward, loss, backward, step |
| Orden canales | Channels LAST: `(B, H, W, C)` | Channels FIRST: `(B, C, H, W)` |
| Conv2D | `Conv2D(filters, kernel_size)` | `nn.Conv2d(in_channels, out_channels, kernel_size)` |
| Train/eval mode | Automatico | `model.train()` / `model.eval()` manual |
| No grad en eval | Automatico | `with torch.no_grad():` obligatorio |

### PyTorch: definir modelo

```python
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)   # in_channels primero
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64*8*8, 64)    # hay que calcular el tamano a mano
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)          # SIN softmax, logits crudos
        return x
```

### PyTorch: loop de entrenamiento

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(EPOCHS):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)              # forward
        loss = criterion(outputs, labels)    # loss
        optimizer.zero_grad()                # limpiar gradientes
        loss.backward()                      # backprop
        optimizer.step()                     # actualizar pesos

    model.eval()
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images.to(device))
            _, predicted = torch.max(outputs, 1)
```

### PyTorch: DataLoader

```python
transform = transforms.ToTensor()   # normaliza [0,1] y cambia HWC -> CHW
dataset = CIFAR10(root="./data", train=True, download=True, transform=transform)
train_set, val_set = random_split(dataset, [45000, 5000])
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
```

---

## 11. Funciones de activacion - Cuando usar cual

| Activacion | Donde | Cuando |
|------------|-------|--------|
| `relu` | Capas ocultas | Siempre (eleccion por defecto) |
| `softmax` | Capa de salida | Clasificacion multiclase (clases excluyentes) |
| `sigmoid` | Capa de salida | Clasificacion binaria o multi-label |
| Ninguna | Capa de salida | Regresion |

---

## 12. Tecnicas de regularizacion (resumen)

| Tecnica | Como se usa | Para que sirve |
|---------|-------------|----------------|
| **Dropout** | `Dropout(0.3)` | Desactiva neuronas aleatoriamente |
| **BatchNormalization** | `BatchNormalization()` | Normaliza activaciones, estabiliza entrenamiento |
| **L2** | `kernel_regularizer=regularizers.l2(1e-4)` | Penaliza pesos grandes |
| **Data Augmentation** | `ImageDataGenerator(rotation_range=25, ...)` | Mas diversidad de datos |
| **EarlyStopping** | Callback | Para antes de sobreajustar |
| **ReduceLROnPlateau** | Callback | Refina aprendizaje en estancamiento |

---

## 13. Guardar y cargar modelos

```python
model.save("mi_modelo.h5")                         # formato HDF5
model.save("mi_modelo.keras")                       # formato nativo Keras
model = keras.models.load_model("mi_modelo.h5")     # cargar
```

---

## 14. model.summary() - Ejemplos explicados

`model.summary()` muestra 3 columnas: **nombre de capa (tipo)**, **output shape** y **num parametros**. Es fundamental saber leerlo e interpretar de donde sale cada numero.

### Como se calculan los parametros

```
Dense(units):     params = input_size * units + units (bias)
Conv2D(f, k):     params = (kernel_h * kernel_w * input_channels * filters) + filters (bias)
BatchNormalization: params = 4 * input_features  (gamma, beta, moving_mean, moving_var)
Embedding(V, D):  params = V * D  (tabla de lookup, sin bias)
LSTM(units):      params = 4 * ((input_size + units) * units + units)
                         = 4 * (input_size * units + units^2 + units)
Flatten, MaxPooling2D, Dropout, GlobalAveragePooling2D: params = 0
```

---

### A) MLP para FashionMNIST

```python
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(10, activation='softmax')
])
```

```
 Layer (type)                Output Shape              Param #
================================================================
 flatten (Flatten)           (None, 784)               0
                                                        -> 28*28 = 784, solo aplana
 dense (Dense)              (None, 512)               401,920
                                                        -> 784*512 + 512 = 401,920
 batch_normalization (BN)   (None, 512)               2,048
                                                        -> 4*512 = 2,048
 dropout (Dropout)          (None, 512)               0
 dense_1 (Dense)            (None, 256)               131,328
                                                        -> 512*256 + 256 = 131,328
 batch_normalization_1 (BN) (None, 256)               1,024
                                                        -> 4*256 = 1,024
 dropout_1 (Dropout)        (None, 256)               0
 dense_2 (Dense)            (None, 10)                2,570
                                                        -> 256*10 + 10 = 2,570
================================================================
 Total params: 538,890
 Trainable params: 537,354
 Non-trainable params: 1,536    <- moving_mean y moving_var de los 2 BN
                                   (512+256)*2 = 1,536
```

**Cosas a notar:**
- Flatten: 28x28 -> 784, **0 parametros** (solo cambia la forma)
- Dropout: **0 parametros** (solo desactiva neuronas, no aprende nada)
- BatchNorm tiene parametros **no entrenables** (moving_mean, moving_var se actualizan con media movil, no con gradiente)
- El output shape siempre es `(None, ...)` donde None = batch_size (variable)

---

### B) CNN para CIFAR10

```python
model = Sequential([
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(32,32,3)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])
```

```
 Layer (type)                Output Shape              Param #
================================================================
 conv2d (Conv2D)            (None, 32, 32, 32)        896
                                                        -> 3*3*3*32 + 32 = 896
                                                        padding="same" mantiene 32x32
 max_pooling2d (MaxPool2D)  (None, 16, 16, 32)        0
                                                        -> divide dimensiones espaciales /2
 conv2d_1 (Conv2D)          (None, 16, 16, 64)        18,496
                                                        -> 3*3*32*64 + 64 = 18,496
 max_pooling2d_1 (MaxPool)  (None, 8, 8, 64)          0
 flatten (Flatten)           (None, 4096)              0
                                                        -> 8*8*64 = 4,096
 dense (Dense)              (None, 64)                262,208
                                                        -> 4096*64 + 64 = 262,208
 dense_1 (Dense)            (None, 10)                650
                                                        -> 64*10 + 10 = 650
================================================================
 Total params: 282,250
```

**Cosas a notar:**
- **Conv2D con `padding='same'`**: las dimensiones espaciales (H, W) se mantienen. Solo cambia la profundidad (num filtros)
- **Conv2D con `padding='valid'`** (default): las dimensiones se reducen en `kernel_size - 1` (ej: 32 -> 30 con kernel 3x3)
- **MaxPooling2D(2,2)**: divide H y W entre 2 (32->16->8)
- **Flatten** despues del ultimo pooling: 8 * 8 * 64 = 4096
- El mayor numero de parametros esta en la **primera Dense despues de Flatten** (tipico cuello de botella). Por eso se usa GlobalAveragePooling2D en modelos modernos

---

### C) CNN profunda con GlobalAveragePooling (crops/seedlings)

```python
model = Sequential([
    Conv2D(32, (3,3), padding='same', activation='relu', input_shape=(128,128,3)),
    BatchNormalization(),
    Conv2D(32, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.25),
    Conv2D(64, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(64, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.25),
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(12, activation='softmax')
])
```

```
 Layer (type)                Output Shape              Param #
================================================================
 conv2d (Conv2D)            (None, 128, 128, 32)      896
                                                        -> 3*3*3*32 + 32
 batch_norm (BN)            (None, 128, 128, 32)      128
                                                        -> 4*32
 conv2d_1 (Conv2D)          (None, 128, 128, 32)      9,248
                                                        -> 3*3*32*32 + 32
 batch_norm_1 (BN)          (None, 128, 128, 32)      128
 max_pooling2d (MaxPool)    (None, 64, 64, 32)        0
 dropout (Dropout)          (None, 64, 64, 32)        0
 conv2d_2 (Conv2D)          (None, 64, 64, 64)        18,496
                                                        -> 3*3*32*64 + 64
 batch_norm_2 (BN)          (None, 64, 64, 64)        256
 conv2d_3 (Conv2D)          (None, 64, 64, 64)        36,928
                                                        -> 3*3*64*64 + 64
 batch_norm_3 (BN)          (None, 64, 64, 64)        256
 max_pooling2d_1 (MaxPool)  (None, 32, 32, 64)        0
 dropout_1 (Dropout)        (None, 32, 32, 64)        0
 global_avg_pool (GAP2D)    (None, 64)                0
                                                        -> media de cada feature map
                                                        32*32 valores -> 1 valor por filtro
 dense (Dense)              (None, 256)               16,640
                                                        -> 64*256 + 256
 batch_norm_4 (BN)          (None, 256)               1,024
 dropout_2 (Dropout)        (None, 256)               0
 dense_1 (Dense)            (None, 12)                3,084
                                                        -> 256*12 + 12
================================================================
 Total params: 87,084
```

**GlobalAveragePooling2D vs Flatten:**
- **Flatten** de `(32, 32, 64)` daria 65,536 valores -> la Dense siguiente tendria `65,536 * 256 + 256 = 16,777,472` params
- **GlobalAveragePooling2D** da solo 64 valores -> la Dense tiene `64 * 256 + 256 = 16,640` params
- Reduce parametros **x1000** y generaliza mejor (menos overfitting)

---

### D) LSTM para sentimiento

```python
model = Sequential([
    Embedding(input_dim=10000, output_dim=64, mask_zero=True),
    LSTM(64, dropout=0.2, recurrent_dropout=0.2),
    Dense(1, activation='sigmoid')
])
# Con secuencias de longitud maxima 200
```

```
 Layer (type)                Output Shape              Param #
================================================================
 embedding (Embedding)      (None, 200, 64)           640,000
                                                        -> 10000 * 64 (tabla de embeddings)
                                                        cada palabra -> vector de 64 dims
 lstm (LSTM)                (None, 64)                33,024
                                                        -> 4 * ((64+64) * 64 + 64)
                                                        = 4 * (8192 + 64) = 33,024
                                                        (4 gates: input, forget, cell, output)
 dense (Dense)              (None, 1)                 65
                                                        -> 64*1 + 1
================================================================
 Total params: 673,089
```

**Cosas a notar:**
- **Embedding** es la capa con mas parametros (vocabulario grande). No tiene bias
- **LSTM tiene 4 gates** (forget, input, cell candidate, output), por eso el x4
- Output shape del LSTM `(None, 64)` porque `return_sequences=False` (solo ultimo timestep). Con `return_sequences=True` seria `(None, 200, 64)`
- La salida es `Dense(1, sigmoid)` para clasificacion binaria

---

### E) Transfer Learning (ResNet50V2 + cabeza custom)

```python
base_model = ResNet50V2(input_shape=(224,224,3), include_top=False, weights='imagenet')
base_model.trainable = False    # Fase 1: todo congelado
# Cabeza custom
x = GlobalAveragePooling2D()(base_model.output)     # (7,7,2048) -> (2048,)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
output = Dense(12, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)
```

```
 Layer (type)                Output Shape              Param #    Trainable
===========================================================================
 resnet50v2 (Functional)    (None, 7, 7, 2048)        23,564,800    N
                                                        (todas las capas del ResNet)
 global_average_pooling2d   (None, 2048)              0              -
 batch_normalization         (None, 2048)              8,192          Y
 dense (Dense)              (None, 256)               524,544        Y
                                                        -> 2048*256 + 256
 batch_normalization_1       (None, 256)               1,024          Y
 dropout (Dropout)          (None, 256)               0              -
 dense_1 (Dense)            (None, 12)                3,084          Y
                                                        -> 256*12 + 12
===========================================================================
 Total params: 24,101,644
 Trainable params: 532,748         <- solo la cabeza se entrena en Fase 1
 Non-trainable params: 23,568,896  <- todo el ResNet congelado + BN stats
```

**Cosas a notar:**
- El backbone ResNet50V2 aparece como una **unica capa** (Functional) con ~23.5M params
- `include_top=False` quita las Dense originales, la ultima salida es `(7, 7, 2048)` para input 224x224
- En **Fase 1** solo se entrenan ~530K params (la cabeza)
- En **Fase 2** se descongelan las ultimas capas del backbone -> Trainable params sube
- `GlobalAveragePooling2D` convierte `(7, 7, 2048)` a `(2048,)` sin parametros

---

### F) Modelo hibrido multi-input (API funcional)

```python
img_in = Input(shape=(32,32,3), name="image")
# ... rama CNN ...
img_feat = Dense(64, name="img_feat")         # salida: (None, 64)

tab_in = Input(shape=(8,), name="tabular")
# ... rama tabular ...
tab_feat = Dense(32, name="tab_feat")         # salida: (None, 32)

combined = Concatenate(name="fusion")([img_feat, tab_feat])  # (None, 96)
z = Dense(64, activation="relu")(combined)
out = Dense(10, activation="softmax", name="class")(z)
```

```
 Layer (type)                Output Shape         Connected to        Param #
==============================================================================
 image (InputLayer)         (None, 32, 32, 3)    -                   0
 conv2d (Conv2D)            (None, 32, 32, 32)   image               896
 max_pooling2d (MaxPool)    (None, 16, 16, 32)   conv2d              0
 conv2d_1 (Conv2D)          (None, 16, 16, 64)   max_pooling2d       18,496
 global_avg_pool (GAP2D)    (None, 64)           conv2d_1            0
 tabular (InputLayer)       (None, 8)            -                   0
 img_feat (Dense)           (None, 64)           global_avg_pool     4,160
 dense (Dense)              (None, 32)           tabular             288
                                                                       -> 8*32 + 32
 tab_feat (Dense)           (None, 32)           dense               1,056
 fusion (Concatenate)       (None, 96)           img_feat, tab_feat  0
                                                                       -> 64 + 32 = 96
 dense_1 (Dense)            (None, 64)           fusion              6,208
                                                                       -> 96*64 + 64
 dropout (Dropout)          (None, 64)           dense_1             0
 class (Dense)              (None, 10)           dropout             650
==============================================================================
 Total params: 31,754
```

**Cosas a notar:**
- En la API funcional el summary muestra la columna **"Connected to"** (que capa alimenta a cual)
- **Concatenate**: une dos tensores. Si img_feat=(64,) y tab_feat=(32,) -> fusion=(96,). **0 parametros**
- **InputLayer**: aparece explicitamente, 0 parametros
- Los nombres (`name="image"`) aparecen en el summary y se usan para pasar datos con diccionarios

---

### Resumen rapido: que capas tienen 0 parametros

| Capa | Params | Por que |
|------|--------|---------|
| Flatten | 0 | Solo cambia la forma |
| MaxPooling2D | 0 | Toma max de ventana, no aprende |
| GlobalAveragePooling2D | 0 | Calcula media, no aprende |
| Dropout | 0 | Mascara aleatoria, no aprende |
| Concatenate | 0 | Solo une tensores |
| Input | 0 | Solo define la entrada |

---

## 15. Utilidades varias

```python
# Ver resumen del modelo
model.summary()   # muestra capas, shapes de salida, num parametros

# Limpiar sesion (entre modelos)
keras.backend.clear_session()

# Reproducibilidad
np.random.seed(42)
tf.random.set_seed(42)

# GPU memory growth
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

---

## 16. Patrones de workflow completos

### A) Clasificacion de imagenes desde cero

1. Cargar datos -> 2. Normalizar (`/255.0`) -> 3. Reshape si hace falta -> 4. Construir modelo (Sequential) -> 5. Compilar -> 6. Entrenar con callbacks -> 7. Evaluar

### B) Transfer Learning con ImageDataGenerator

1. Crear generadores (augmentation solo en train) -> 2. Cargar modelo pre-entrenado (`include_top=False`) -> 3. Congelar backbone -> 4. Anadir cabeza nueva -> 5. Fase 1: entrenar cabeza (lr=1e-3) -> 6. Fase 2: descongelar ultimas capas, fine-tune (lr=1e-5)

### C) NLP con LSTM

1. Limpiar texto -> 2. Tokenizar (`Tokenizer`) -> 3. Pad sequences -> 4. Modelo: Embedding + LSTM + Dense(sigmoid) -> 5. Compilar con `binary_crossentropy` -> 6. Entrenar con EarlyStopping

---

## 17. Errores comunes / cosas a recordar

- **Olvidar normalizar** los datos de entrada (especialmente imagenes)
- **Usar `categorical_crossentropy` con labels enteros** (hay que usar `sparse_categorical_crossentropy`)
- **No congelar el backbone** en la fase 1 de transfer learning
- **Usar lr alto en fine-tuning** (debe ser ~100x menor que en fase 1)
- **Shufflear los datos de validacion/test** (no se debe)
- **Aplicar augmentation a validacion** (no se debe, solo a train)
- **Olvidar `model.eval()` en PyTorch** al evaluar (afecta Dropout y BatchNorm)
- **Olvidar `with torch.no_grad():`** en PyTorch al evaluar
- **Hacer `scaler.fit_transform(X_test)`** en vez de solo `scaler.transform(X_test)`
- En PyTorch `nn.CrossEntropyLoss()` ya incluye softmax, no poner softmax en la ultima capa
