import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

# Проверяем существование директории
data_path = 'dataset/cats_dogs'
if not os.path.exists(data_path):
    print(f"Ошибка: Директория {data_path} не существует!")
    exit()

# Подготовка данных с использованием image_dataset_from_directory
train_dataset = tf.keras.utils.image_dataset_from_directory(
    data_path,
    validation_split=0.2,
    subset="training",
    seed=21,
    image_size=(128, 128),
    batch_size=128
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    data_path,
    validation_split=0.2,
    subset="validation",
    seed=13,
    image_size=(128, 128),
    batch_size=32
)

# Получаем имена классов
class_names = train_dataset.class_names
print(f"Классы: {class_names}")
print(f"Количество классов: {len(class_names)}")

# Нормализация данных
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))

# Создание модели
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(16, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(10, activation='relu'),
    tf.keras.layers.Dense(len(class_names), activation='softmax')  # Автоматическое определение количества классов
])

# Компиляция и обучение
model.compile(
    optimizer='adam', 
    loss='sparse_categorical_crossentropy',  # Изменено на sparse_categorical_crossentropy
    metrics=['accuracy']
)

# Выводим информацию о модели
model.summary()

# Обучение
history = model.fit(
    train_dataset, 
    epochs=30, 
    validation_data=val_dataset,
    verbose=1
)

# Оценка
test_loss, test_accuracy = model.evaluate(val_dataset)
print(f'Точность на тестовых данных: {test_accuracy:.4f}')

# Визуализация
# Берем один батч данных для визуализации
for images, labels in val_dataset.take(1):
    predictions = model.predict(images)
    
    # Визуализируем первые 3 изображения
    plt.figure(figsize=(12, 4))
    for i in range(5):
        plt.subplot(1, 5, i+1)
        # Преобразуем изображение обратно для отображения
        img = images[i].numpy()
        # Денормализуем для корректного отображения
        img = img * 255
        img = np.clip(img, 0, 255).astype('uint8')
        
        plt.imshow(img)
        predicted_class = class_names[np.argmax(predictions[i])]
        true_class = class_names[labels[i]]
        plt.title(f'Предсказано: {predicted_class}\nИстинное: {true_class}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# Дополнительно: графики обучения
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Точность обучения')
plt.plot(history.history['val_accuracy'], label='Точность валидации')
plt.title('Точность модели')
plt.xlabel('Эпохи')
plt.ylabel('Точность')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Потери обучения')
plt.plot(history.history['val_loss'], label='Потери валидации')
plt.title('Потери модели')
plt.xlabel('Эпохи')
plt.ylabel('Потери')
plt.legend()

plt.tight_layout()
plt.show()