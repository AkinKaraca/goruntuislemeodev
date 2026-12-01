# Canny adımları için kişisel çalışma kılavuzu

Bu dosya, kendi deneyini yapıp Canny açıklamasını kendi cümlelerinle yazman için soru ve gözlem alanları içerir. [Canny betiği](görev8.py) · [Aşama görselleri](sonuclar/görev8.png)

## 5×5 Gauss ile gürültü bastırma

- Gauss öncesi ve sonrası küçük parlaklık sıçramaları nasıl değişti?
- Yumuşatma zayıf bir gerçek kenarı hangi durumda etkileyebilir?

Kendi görüntümden gözlem

## Sobel ile gradyan hesaplama

- Gradyan büyüklüğü ve yönü, seçtiğin bir kenar hakkında hangi bilgileri ayrı ayrı verdi?
- Seçtiğin yatay ya da dikey kenarda hangi bileşen baskın çıktı?

Kendi görüntümden gözlem

## Maksimum olmayanların bastırılması

- Aynı kenarın gradyan görüntüsündeki ve bastırma sonrasındaki kalınlığını karşılaştır. Hangi iki komşunun seçildiğini kendi örneğin üzerinden açıkla.

Kendi görüntümden gözlem

## Histerezis eşikleme

- Güçlü bir kenara bağlı zayıf bir piksel ile tek başına kalan zayıf bir pikselin sonuçlarını karşılaştır.
- Betikteki `dusuk, yuksek = 40, 100` değerlerini değiştirip yeniden çalıştır. Hangi kenar parçaları kayboldu veya korundu?

Kendi görüntümden gözlem
