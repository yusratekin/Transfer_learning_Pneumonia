'''
Zatürre sınıflandırması için transfer öğrenme uygulaması
Zatürre, akciğerlerin enfeksiyonudur ve tıbbi görüntüleme yoluyla teşhis edilebilir. Bu kod, önceden eğitilmiş bir derin öğrenme modelini kullanarak zatürre sınıflandırması yapmak için transfer öğrenme yöntemini uygular.
Zatürre verisetine buradan ulaşabilirsiniz: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

transfer learning model: densenet121

'''

# import libraries
from tensorflow.keras.applications import DenseNet121 # transfer learning model
from tensorflow.keras.preprocessing.image import ImageDataGenerator # goruntu verisi yukleme ve data augmentasyonu icin
from tensorflow.keras.models import Sequential # model olusturma
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout # model katmanlari
from tensorflow.keras.models import Model # model olusturma
from tensorflow.keras.optimizers import Adam # optimizasyon algoritmasi
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau # erken durdurma ve model kaydetme 

import matplotlib.pyplot as plt # grafik cizimi
import os # dosya islemleri
import numpy as np # sayisal islemler
import tensorflow as tf # derin ogrenme kutuphanesi
from sklearn.metrics import classification_report, ConfusionMatrixDisplay # karisiklik matrisi ve siniflandirma raporu

# Load data augmentation and augmentation and preprocessing
train_datagen = ImageDataGenerator(
    rescale=1/255.0, # piksel degerlerini 0-1 arasina getir
    horizontal_flip=True, # yatay çevirme
    rotation_range=10, # rastgele donme
    brightness_range=[0.8,1.2], # parlaklik degisimi
    validation_split=0.1, # validation verisi icin bolme
) # train data = train + validation 

test_datagen = ImageDataGenerator(
    rescale=1/255.0, # piksel degerlerini 0-1 arasina getir
) # test icin sadece normalizasyon


DATA_DIR = 'chest_xray' # veri seti dizini
IMG_SIZE = (224,224) # modelin bekledigi goruntu boyutu
BATCH_SIZE = 32 # batch boyutu
CLASS_MODE = 'binary' # ikili siniflandirma

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'train'), # egitim verisinin bulundugu klasor
    target_size=IMG_SIZE, # Goruntuleri IMD_SIZE boyutuna yeniden boyutlandirma
    batch_size=BATCH_SIZE, # batch boyutu
    class_mode=CLASS_MODE, # ikili siniflandirma ( zaturre var/yok)
    subset='training', # egitim verisi
    shuffle=True # veriyi karistirma
)

val_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'train'), # validation verisinin bulundugu klasor
    target_size=IMG_SIZE, # Goruntuleri IMG_SIZE boyutuna yeniden boyutlandirma
    batch_size=BATCH_SIZE, # batch boyutu
    class_mode=CLASS_MODE, # ikili siniflandirma ( zaturre var/yok)
    subset='validation', # validation verisi
    shuffle=False # veriyi karistirma
)

test_gen = test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'test'), # test verisinin bulundugu klasor
    target_size=IMG_SIZE, # Goruntuleri IMG_SIZE boyutuna yeniden boyutlandirma
    batch_size=BATCH_SIZE, # batch boyutu
    class_mode=CLASS_MODE, # ikili siniflandirma ( zaturre var/yok)
    shuffle=False # veriyi karistirma
)       

# Basic visualization 

class_names = list(train_gen.class_indices.keys()) # sinif isimleri
images, labels = next(train_gen) # bir batch goruntu ve etiket al

''' 
plt.figure(figsize=(12, 8)) # grafik boyutu
for i in range(4): # ilk 8 goruntuyu goster
    ax = plt.subplot(2, 4, i + 1) # 2 satir 4 sutun
    ax.imshow(images[i]) # goruntuyu goster
    ax.set_title(class_names[int(labels[i])]) # sinif ismini baslik olarak ayarla
    ax.axis('off') # eksenleri kapat
plt.tight_layout() # layout duzenlemesi
plt.show() # grafigi goster
'''
# transfer learning modelin tanimlanmasi: densenet121

base_model = DenseNet121(
    weights='imagenet', # onceden egitilmis modelin agirliklar
    include_top=False, # son katmanlari dahil etme
    input_shape=(*IMG_SIZE, 3) # girdi boyutu
)
base_model.trainable = False # base modelin agirliklarini dondur, yani base modelin agirliklari egitilmez

x = base_model.output # base modelin cikisi
x = GlobalAveragePooling2D()(x) # global average pooling katmani
x = Dense(512, activation='relu')(x) # fully connected katman
x = Dropout(0.5)(x) # dropout katmani
pred = Dense(1, activation='sigmoid')(x) # cikis katmani

model = Model(inputs=base_model.input, outputs=pred) # modelin tanimlanmasi


# modelin derlenmesi ve callbacklerin tanimlanmasi

model.compile(
    optimizer=Adam(learning_rate=1e-4), # optimizasyon algoritmasi
    loss='binary_crossentropy', # kayip fonksiyonu
    metrics=['accuracy'] # basari metriği
)

callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True), # erken durdurma
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6), # ogrenme oranini azaltma
    ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True) # en iyi modeli kaydetme
]

print("Model Summary:")
print(model.summary()) # model ozeti

# modelin egitilmesi ve sonuclarin degerlendirilmesi

history = model.fit(
    train_gen, # egitim verisi
    epochs=10, # epoch sayisi
    validation_data=val_gen, # validation verisi
    callbacks=callbacks, # callbackler
    verbose=1
)


# modelin test verisi ile degerlendirilmesi
pred_prods = model.predict(test_gen, verbose=1) # test verisi ile tahmin yapma
pred_labels = (pred_prods > 0.5).astype(int).ravel() 
true_labels = test_gen.classes # gercek etiketler

cm = ConfusionMatrixDisplay.from_predictions(true_labels, pred_labels)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)

plt.figure(figsize=(8, 6))
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.show()