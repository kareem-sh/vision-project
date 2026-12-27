# C — Letter Recognition with Template Matching

## مسار المهمة C داخل البرنامج
بعد أن يجهز B كائن `Grid`، يستدعي `letters.read_grid(found)` ويمر على كل `(row, col)`. `cell_image` يقص الصورة المسطحة إلى خلية 64×64. `read_cell` يجهز الخلية عبر `normalize_letter`: قص الهامش، threshold، اختيار المكوّن، ثم توحيد الحجم. في أول استخدام، `load_templates` يجهز صور A–Z من `data/templates/`. بعدها ضرب مصفوفة القوالب بمتجه الخلية ينتج scores، و`read_cell` يعيد أفضل ثلاثة أحرف. `read_grid` يجمع أفضل حرف ودرجته والبدائل لكل الخلايا. D يستعمل المصفوفة للبحث، ويحتفظ بالبدائل كي يحاول تصحيح خلية مشكوك بها عند الحاجة.

```text
Grid.warped → خلية → normalize_letter → compare with templates
            → matrix + confidence + alternatives → Task D
```

## الفكرة من الصفر
لدينا صورة لكل خلية. نريد اختيار حرف من A إلى Z. بدلاً من تدريب نموذج، نقارن شكل الخلية مع صور قوالب جاهزة لحروف مطبوعة بخطوط مختلفة. هذا Classical Computer Vision، وليس OCR مدرباً.

| المصطلح | ما هو؟ | أين يظهر؟ |
|---|---|---|
| Template | صورة مرجعية لحرف معروف | `data/templates/*.png` |
| Binarization | فصل foreground عن background | `normalize_letter` |
| Connected component | مجموعة pixels متجاورة | فصل جسم الحرف عن آثار الإطار |
| Bounding box | أصغر مستطيل يحيط بالمكوّن | قص الحرف قبل التطبيع |
| Correlation score | رقم تشابه بين شكلين | ترتيب الحروف الأقرب |
| Feature | قياس رقمي لشكل الحرف | مساعدة عند تقارب القوالب |

## خط القراءة خطوة خطوة
1. نقص هامش الخلية حتى نقلل خطوط الشبكة.
2. Otsu يحولها إلى حبر/خلفية. إذا الخلية شبه فارغة نرجع `?`.
3. نستخدم Connected Components ونختار أكبر مكوّن مناسب باعتباره الحرف.
4. نقص Bounding box، ونصغر/نكبر الحرف ليكون أطول ضلع 28 داخل لوحة 32×32. نحافظ على aspect ratio حتى يبقى I رفيعاً.
5. نجهز قوالب الخطوط بالطريقة نفسها. نقارن الخلية بكل قالب، ونحتفظ بأفضل score لكل حرف.
6. نرجع أفضل ثلاثة احتمالات. إذا الأول والثاني متقاربان، تدخل Shape Features مثل عدد الثقوب ونسبة العرض إلى الارتفاع.

| الدالة | مسؤوليتها |
|---|---|
| `normalize_letter` | استخراج الحرف وتوحيد حجمه |
| `load_templates` | تجهيز قوالب A–Z مرة واحدة |
| `as_unit_vector` | تجهيز الأرقام لمقارنة correlation |
| `shape_features` | حساب قياسات شكل إضافية |
| `read_cell` | أفضل المرشحين لخلية واحدة |
| `read_grid` | تطبيق القراءة على كل الشبكة |

## مقتطفات من كودنا
```python
inside = cell[BORDER:cell.shape[0] - BORDER,
              BORDER:cell.shape[1] - BORDER]
binary = video.binarize_otsu(inside)
count, labels, stats, centers = cv.connectedComponentsWithStats(binary)
```
`labels` تقول لأي مكوّن ينتمي كل pixel؛ `stats` فيها صندوق ومساحة كل مكوّن.

```python
values = picture.astype(np.float32).ravel()
values = values - values.mean()
return values / np.linalg.norm(values)
```
نطرح المتوسط ونوحّد طول المتجه. بعدها dot product يقيس التشابه المطبّع.

```python
all_scores = _matrix[0] @ as_unit_vector(picture)
```
هذه Matrix multiplication تقارن الخلية مع كل القوالب دفعة واحدة، بدلاً من حلقة استدعاء OpenCV لكل قالب.

## كيف تشرح النتيجة؟
Score مرتفع يعني أن النمط قريب من القالب، لكنه ليس احتمالاً مثل 95%. القوالب الستة تقريباً تزيد تنوع الخطوط. ميزات الشكل تساعد عندما تتشابه O وQ أو I وL، لكنها لا تجعل القراءة معصومة من الخطأ. `read_grid` يحتفظ بالمرشحين كي يستطيع البحث D الاستفادة من ثاني أفضل حرف.

## أسئلة مقابلة
- لماذا تطبيع الحجم؟ لتكون المقارنة عادلة رغم اختلاف حجم الحرف داخل الخلية.
- لماذا لا نضغط كل حرف إلى مربع؟ لأن ذلك يشوه نسبة العرض إلى الارتفاع.
- لماذا لا نكتفي بأفضل حرف؟ لأن حرفاً ملتبساً قد يصححه البحث إذا كان ضمن المرشحين وبدرجة ثقة ضعيفة.
- ما الحدود؟ خط غير موجود بالقوالب، blur قوي، أو تلامس الحرف مع حدود الخلية قد يخفض الدقة.
