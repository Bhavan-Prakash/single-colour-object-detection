# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
# from tensorflow.keras.datasets import mnist
# from tensorflow.keras.utils import to_categorical

# (x_train, y_train), (x_test, y_test) = mnist.load_data()


# x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
# x_test = x_test.reshape(-1, 28, 28, 1) / 255.0
# y_train = to_categorical(y_train)
# y_test = to_categorical(y_test)

# model = Sequential([
#     Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
#     MaxPooling2D((2,2)),
#     Flatten(),
#     Dense(128, activation='relu'),
#     Dense(10, activation='softmax') 
# ])

# model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
# model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
# model.save("model/gesture_model.h5")



import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import numpy as np
import os

os.makedirs("model", exist_ok=True)

def create_improved_model(input_shape=(28, 28, 1), num_classes=26):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        Dropout(0.25),
        
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    return model

def load_dataset(dataset_choice='emnist'):
    
    if dataset_choice == 'emnist':
        try:
            from emnist import extract_training_samples, extract_test_samples
            print("Loading EMNIST Letters dataset...")
            
            x_train, y_train = extract_training_samples('letters')
            x_test, y_test = extract_test_samples('letters')
            
            y_train = y_train - 1
            y_test = y_test - 1
            
            num_classes = 26
            print(f"EMNIST Letters loaded: {len(x_train)} training samples, {len(x_test)} test samples")
            
        except (ImportError, Exception) as e:
            print(f"EMNIST loading failed: {e}")
            print("Falling back to MNIST digits...")
            dataset_choice = 'mnist'
    
    if dataset_choice == 'mnist':
        from tensorflow.keras.datasets import mnist
        print("Loading MNIST digits dataset...")
        
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        num_classes = 10
        print(f"MNIST loaded: {len(x_train)} training samples, {len(x_test)} test samples")
    
    return (x_train, y_train), (x_test, y_test), num_classes

def preprocess_data(x_train, y_train, x_test, y_test, num_classes):
    print("Preprocessing data...")
    
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    
    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)
    
    print(f"Data preprocessed - Training shape: {x_train.shape}, Test shape: {x_test.shape}")
    return x_train, y_train, x_test, y_test

def train_model(x_train, y_train, x_test, y_test, num_classes):
    print("Creating and compiling model...")
    
    model = create_improved_model(num_classes=num_classes)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=0.0001,
            verbose=1
        )
    ]
    
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        fill_mode='nearest'
    )
    
    datagen.fit(x_train)
    
    print("Starting training...")
    
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=32),
        epochs=30,  
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

def main():
    print("=== Starting Model Training ===")
    
   
    (x_train, y_train), (x_test, y_test), num_classes = load_dataset('mnist')
    
    x_train, y_train, x_test, y_test = preprocess_data(x_train, y_train, x_test, y_test, num_classes)
    
    model, history = train_model(x_train, y_train, x_test, y_test, num_classes)
    
    print("\n=== Final Evaluation ===")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Final Test Accuracy: {test_accuracy:.4f}")
    print(f"Final Test Loss: {test_loss:.4f}")
    
    model_filename = "model/improved_gesture_model.h5"
    model.save(model_filename)
    print(f"\n=== Model Saved ===")
    print(f"Model saved as: {model_filename}")
    
    with open("model/model_info.txt", "w") as f:
        f.write(f"Model Type: {'EMNIST Letters' if num_classes == 26 else 'MNIST Digits'}\n")
        f.write(f"Number of Classes: {num_classes}\n")
        f.write(f"Final Test Accuracy: {test_accuracy:.4f}\n")
        f.write(f"Final Test Loss: {test_loss:.4f}\n")
        f.write(f"Input Shape: (28, 28, 1)\n")
    
    print("Training completed successfully!")
    return model


if __name__ == "__main__":
    model = main()