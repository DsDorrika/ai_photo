import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

# Проверяем существование директории
data_path = 'dataset/sky_objects'  # Изменил путь
if not os.path.exists(data_path):
    print(f"Ошибка: Директория {data_path} не существует!")
    exit()

# Подготовка данных
train_dataset = tf.keras.utils.image_dataset_from_directory(
    data_path,
    validation_split=0.5,
    subset="training",
    seed=21,
    image_size=(128, 128),
    batch_size=128,
    label_mode='int'  # Явно указываем режим меток
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    data_path,
    validation_split=0.2,
    subset="validation",
    seed=13,
    image_size=(128, 128),
    batch_size=32,
    label_mode='int'
)

# Получаем имена классов
class_names = train_dataset.class_names
print(f"Классы: {class_names}")
print(f"Количество классов: {len(class_names)}")

# Нормализация данных
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))

# Улучшенная модель с добавлением слоев
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),  # Добавил dropout для регуляризации
    tf.keras.layers.Dense(len(class_names), activation='softmax')
])

# Компиляция модели
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Обучение (25 эпох как в задании)
history = model.fit(
    train_dataset,
    epochs=25,  # Изменил на 25 эпох
    validation_data=val_dataset,
    verbose=1
)

# Оценка модели
test_loss, test_accuracy = model.evaluate(val_dataset)
print(f'Точность на тестовых данных: {test_accuracy:.4f}')

# Функция для определения цвета рамки
def get_frame_color(class_name):
    if class_name == 'quadcopter':
        return 'green'
    elif class_name == 'bird':
        return 'red'
    else:
        return 'blue'  # для фона

# Визуализация с цветными рамками
for images, labels in val_dataset.take(1):
    predictions = model.predict(images)
    
    plt.figure(figsize=(15, 5))
    for i in range(5):
        plt.subplot(1, 5, i+1)
        img = images[i].numpy()
        img = img * 255
        img = np.clip(img, 0, 255).astype('uint8')
        
        predicted_class = class_names[np.argmax(predictions[i])]
        true_class = class_names[labels[i]]
        frame_color = get_frame_color(predicted_class)
        
        plt.imshow(img)
        # Добавляем рамку соответствующего цвета
        plt.gca().add_patch(plt.Rectangle((0, 0), 127, 127, 
                                        fill=False, 
                                        edgecolor=frame_color, 
                                        linewidth=3))
        
        title = f'Предсказано: {predicted_class}'
        
        plt.title(title)
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# Графики обучения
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

# Сохранение модели
model.save('sky_guard_model.h5')
print("Модель сохранена как 'sky_guard_model.h5'")

# После получения class_names в __init__.py
class_names = train_dataset.class_names
print(f"Классы: {class_names}")
print(f"Количество классов: {len(class_names)}")

# Сохраняем для использования в main.py
import json
with open('class_names.json', 'w') as f:
    json.dump(class_names, f)
print("Имена классов сохранены в class_names.json")