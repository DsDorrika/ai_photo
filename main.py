import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import json

class SkyObjectDetector:
     def __init__(self, model_path='sky_guard_model.h5'):
        """Инициализация детектора с загрузкой модели"""
        self.model = tf.keras.models.load_model(model_path)

        # Загрузка имен классов из файла
        try:
            with open('class_names.json', 'r') as f:
                self.class_names = json.load(f)
        except:
            print("Внимание: файл class_names.json не найден. Используются классы по умолчанию.")
            self.class_names = ['background', 'bird', 'quadcopter']  # Порядок как в обучении

        print(f"Загружены классы: {self.class_names}")
        
     def preprocess_image(self, image_path):
        """Подготовка изображения для модели"""
        # Загрузка и изменение размера изображения
        image = Image.open(image_path)
        image = image.resize((128, 128))
        
        # Конвертация в RGB если нужно
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        # Преобразование в numpy array и нормализация
        image_array = np.array(image) / 255.0
        # Добавление dimension для батча
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array, image
    
     def predict_image(self, image_path):
        """Предсказание класса для одного изображения"""
        try:
            # Подготовка изображения
            processed_image, original_image = self.preprocess_image(image_path)
            
            # Предсказание
            predictions = self.model.predict(processed_image)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class_idx]
            predicted_class = self.class_names[predicted_class_idx]
            
            return predicted_class, confidence, original_image, predictions[0]
            
        except Exception as e:
            print(f"Ошибка при обработке изображения: {e}")
            return None, None, None, None
     
     def get_frame_color(self, class_name):
        """Определение цвета рамки по классу"""
        color_map = {
            'quadcopter': 'green',
            'bird': 'red', 
            'background': 'blue'
        }
        return color_map.get(class_name, 'gray')
     
     def display_result(self, image_path, show_confidence=True):
        """Отображение результата с визуализацией"""
        predicted_class, confidence, image, all_predictions = self.predict_image(image_path)
        
        if predicted_class is None:
            return
        
        # Создание графика
        plt.figure(figsize=(12, 5))
        
        # Отображение изображения с рамкой
        plt.subplot(1, 2, 1)
        plt.imshow(image)
        frame_color = self.get_frame_color(predicted_class)
        
        # Добавление цветной рамки
        plt.gca().add_patch(plt.Rectangle((0, 0), image.width-1, image.height-1, 
                                        fill=False, 
                                        edgecolor=frame_color, 
                                        linewidth=8))
        
        title = f'Предсказанный класс: {predicted_class}'
        if predicted_class == 'bird':
            title += '\nТРЕВОГА! Обнаружена птица!'
        elif predicted_class == 'quadcopter':
            title += '\nКвадрокоптер - разрешено'
        else:
            title += '\nФон - безопасно'
            
        if show_confidence:
            title += f'\nУверенность: {confidence:.2%}'
            
        plt.title(title, fontsize=12, fontweight='bold')
        plt.axis('off')
        
        # Отображение вероятностей для всех классов
        plt.subplot(1, 2, 2)
        colors = ['red' if cls == 'bird' else 'green' if cls == 'quadcopter' else 'blue' 
                 for cls in self.class_names]
        bars = plt.barh(self.class_names, all_predictions, color=colors)
        plt.xlabel('Вероятность')
        plt.title('Распределение вероятностей по классам')
        plt.xlim(0, 1)
        
        # Добавление значений на барплот
        for bar, prob in zip(bars, all_predictions):
            plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{prob:.2%}', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # Вывод в консоль
        print("\n" + "="*50)
        print(f"РЕЗУЛЬТАТ АНАЛИЗА:")
        print(f"Изображение: {os.path.basename(image_path)}")
        print(f"Предсказанный класс: {predicted_class}")
        print(f"Уверенность: {confidence:.2%}")
        
        if predicted_class == 'bird':
            print("СИГНАЛ ТРЕВОГИ: Обнаружена птица!")
        elif predicted_class == 'quadcopter':
            print("Квадрокоптер - разрешенный объект")
        else:
            print("Фон - объекты не обнаружены")
        print("="*50)

def main():
    """Основная функция для интерактивного тестирования"""
    # Инициализация детектора
    try:
        detector = SkyObjectDetector()
    except Exception as e:
        print(f"Ошибка при загрузке модели: {e}")
        print("Убедитесь, что файл модели 'sky_guard_model.h5' находится в текущей директории")
        return
    
    print("\n" + "="*60)
    print("        СИСТЕМА ОХРАНЫ ВОЗДУШНОГО ПРОСТРАНСТВА")
    print("="*60)
    print("Классификация объектов:")
    print("ЗЕЛЕНАЯ рамка - квадрокоптер")
    print("КРАСНАЯ рамка - птица (ТРЕВОГА)")
    print("СИНЯЯ рамка - фон/небо")
    print("="*60)
    
    while True:
        print("\nВыберите действие:")
        print("1 - Протестировать изображение")
        print("2 - Протестировать несколько изображений из папки")
        print("3 - Выйти")
        
        choice = input("\nВведите номер действия (1-3): ").strip()
        
        if choice == '1':
            # Тестирование одного изображения
            image_path = input("Введите путь к изображению: ").strip()
            
            if not os.path.exists(image_path):
                print("❌ Файл не найден! Проверьте путь.")
                continue
                
            print("\nАнализ изображения...")
            detector.display_result(image_path)
            
        elif choice == '2':
            # Тестирование нескольких изображений из папки
            folder_path = input("Введите путь к папке с изображениями: ").strip()
            
            if not os.path.exists(folder_path):
                print("❌ Папка не найдена! Проверьте путь.")
                continue
            
            # Поиск изображений в папке
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            image_files = []
            
            for file in os.listdir(folder_path):
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    image_files.append(os.path.join(folder_path, file))
            
            if not image_files:
                print("❌ В папке не найдены изображения!")
                continue
            
            print(f"\nНайдено {len(image_files)} изображений:")
            
            for i, image_path in enumerate(image_files, 1):
                print(f"\n[{i}/{len(image_files)}] Анализ: {os.path.basename(image_path)}")
                detector.display_result(image_path, show_confidence=False)
                input("Нажмите Enter для продолжения...")
                
        elif choice == '3':
            print("Выход из программы. До свидания!")
            break
            
        else:
            print("Неверный выбор! Введите 1, 2 или 3.")

# Функция для быстрого тестирования без интерактивного режима
def quick_test(image_path):
    """Быстрое тестирование одного изображения"""
    detector = SkyObjectDetector()
    detector.display_result(image_path)

if __name__ == "__main__":
    main()
