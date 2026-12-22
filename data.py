import numpy as np
from scipy.ndimage import affine_transform, map_coordinates
from sklearn.datasets import load_digits


SEED = 42
SIDE = 40
SHIFT = 7.0 # максимальный сдвиг
ANGLE = np.pi / 3 # максимальный угол поворота
OCC = (0.0, 0.20, 0.40, 0.60, 0.80) # доли перекрытия
PAIR_OCC = (0.1, 0.25, 0.4, 0.55, 0.7) # доли перекрытия пары объектов
NOISE = (0.0, 0.075, 0.15, 0.225, 0.30) # уровни шума
SHAPES = ('Овал', 'Прямоугольник', 'Треугольник')
CENTER = np.full(2, (SIDE - 1) / 2) # центр кадра
Y, X = np.indices((SIDE, SIDE)) - CENTER[0]



def figure_bank(size, seed, families=None, scales=None):
    """Создание набора фигур для эксперимента."""

    rng = np.random.default_rng(seed)
    bank = []
    kinds = rng.integers(3, size=size) if families is None else families
    if scales is None:
        scales = np.ones(size) # Масштаб по умолчанию равен 1
    
    for kind, scale in zip(kinds, scales):
        ax, ay = scale * rng.uniform([7, 5], [10, 8])
        x = X / ax
        y = Y / ay
        if kind == 0: # Овал
            sdf = 1 - np.sqrt(x * x + y * y)
        elif kind == 1: # Прямоугольник
            sdf = 1 - np.maximum(np.abs(x), np.abs(y))
        else: # Треугольник
            sdf = np.minimum.reduce((y + 1, 1 - y, 0.5 * (y + 1) - np.abs(x + 0.1)))
        mask = np.clip(0.5 + 6 * sdf, 0, 1) # маска с плавным переходом на границе
        cx, cy = rng.uniform(-0.45, 0.45, size = 2) # случайные координаты центра пятна внутри шаблона
        dot = np.exp(-((x - cx)**2 + (y - cy)**2) / 0.1)
        intensity = np.clip(rng.uniform(0.5, 0.8) + 0.1 * x - 0.1 * y - 0.25 * dot, 0, 1) # яркость с плавным переходом для пятна
        bank.append(np.stack((mask * intensity, mask))) # маска яркости и маска силуэта
    return np.asarray(bank, dtype=np.float32)


def digit_banks(seed, counts):
    """Подгогтовка шаблона рукописных цифр"""

    digits = load_digits().images.astype(np.float32) / 16 # яркость от 0 до 1
    selected = np.random.default_rng(seed).permutation(len(digits))[:sum(counts)]
    grid = np.indices((18, 18), dtype=np.float32) * (7 / 17) # увеличение размера с 8 x 8 до 18 x 18
    start = (SIDE - 18) // 2
    bank = np.zeros((len(selected), 2, SIDE, SIDE), np.float32) 
    
    for i, index in enumerate(selected):
        patch = digits[index] # выбор исходного изображения
        bank[i, 0, start:start + 18, start:start + 18] = map_coordinates(patch, grid, order=1) # увеличение изображения цифры
        bank[i, 1, start:start + 18, start:start + 18] = map_coordinates((patch > 0).astype(np.float32), grid, order=1) # маска силуэта цифры
    return np.split(bank, np.cumsum(counts)[:-1]) # деление массива шаблонов на наборы заданных размеров


def clean_render(template, position):
    """Поворачивает и сдвигает чистый шаблон"""

    tx, ty, alpha = position * (SHIFT, SHIFT, ANGLE) # сдвиги и угол поворота
    c = np.cos(alpha)
    s = np.sin(alpha)
    inv = np.array([[c, -s],[s, c]]) # матрица обратного преобразования
    offset = CENTER - inv @ (CENTER + [ty, tx]) # поправка координат вокруг центра для сдвига объекта
    return np.stack([affine_transform(channel, inv, offset, order=1, mode='grid-constant')
                     for channel in template])


def occluder(mask, fraction, projection):
    """Построение маски перекрытия"""

    num = int(round(mask.sum() * fraction)) # число перекрытых пикселей
    if num == 0:
        return np.zeros_like(mask)
    return projection <= np.partition(projection[mask], num - 1)[num - 1] # сравнение с порогом для получения маски области


def samples(bank, seed, conditions=None):
    """Кадры одного объекта с перекрытием"""

    rng = np.random.default_rng(seed)
    ids = []
    inputs = []
    positions = []
    targets = []
    covers = []
    for i, template in enumerate(bank):
        position = rng.uniform(-1, 1, 3).astype(np.float32) # выбор сдвига и угла повтрота
        target = clean_render(template, position) # отрисовка шаблона в выбранной позиции
        direction = rng.uniform(0, 2 * np.pi)
        projection = X * np.cos(direction) + Y * np.sin(direction)
        shade = rng.uniform(0.15, 0.85) # яркость перекрытия
        noise = rng.normal(size=(SIDE, SIDE)).astype(np.float32) # стандартный гауcсов шум
        levels = conditions
        if levels is None:
            levels = [(0.0 if i % 4 == 0 else rng.uniform(0, 0.8), rng.uniform(0, 0.30))]

        silhouette = target[1] > 0.5
        for frac, sigma in levels:
            cover = occluder(silhouette, frac, projection) # маска перекрытия
            image = np.clip(np.where(cover, shade, target[0]) + sigma * noise, 0, 1)
            inputs.append(np.stack((template[0], image))) # исходный шаблон и наблюдаемый кадр
            positions.append(position) # эталонная позиция
            targets.append(target) # чистая отрисовка
            covers.append(cover) # перекрытие
            ids.append((i, frac, sigma, (cover & silhouette).sum() / silhouette.sum()))
    meta = np.asarray(ids) # Сохранение метаданных

    return (np.asarray(inputs, np.float32), 
            bank[meta[:,0].astype(int), None],
            np.asarray(positions)[:,None], 
            np.asarray(targets)[:, None],
            np.asarray(covers, np.float32)[:, None], 
            meta,
    )

def composite_numpy(layers):
    """Сборка кадра"""

    back, front = layers
    return front[0] + (1 - front[1]) * back[0] # яркость передней фигуры и видной части задней


def pair_samples(count, seed, conditions=None):
    """Генерация кадров с парой перекрывающихся объектов"""

    rng = np.random.default_rng(seed)
    pairs = []
    banks = []
    positions = []
    targets = []
    covers = []
    meta = []
    for i in range(count):
        levels = conditions
        if levels is None:
            levels = [(rng.uniform(0.10, 0.70),rng.uniform(0,0.3))] # выбор перекрытия
        wanted = sorted({level for level, _ in levels}) # сортировка уникальных уровней перекрытия
        
        # Генерация шаблонов со всеми перекрытиями из wanted
        for _ in range(120):
            family = [(i // 3) % 3, i % 3] # выбор типа задней и передней фигуры
            areas = np.array([np.pi, 4.0, 2.0]) # нормированные площади фигур
            scales = np.array([0.8, 1.0]) * np.sqrt(np.pi / areas[family]) # приведение к сопоставимому размеру
            bank = figure_bank(2, int(rng.integers(2**30)),family,scales) # генерация двух шаблона с заданным типом и масштабом
            
            direction = rng.uniform(0, 2 * np.pi)
            ray = np.array([np.cos(direction), np.sin(direction)]) # перевод угла в единичный вектор (x, y)
            normal = np.array([-ray[1], ray[0]])
            front_xy = -rng.uniform(0.6, 0.85) * ray + rng.uniform(-0.15, 0.15) * normal # добавление сдвига
            front_p = np.r_[front_xy, rng.uniform(-1,1)].astype(np.float32) # добавление случайного угла
            rear_angle = rng.uniform(-1, 1) # нормированный угол задней фигуры
            front = clean_render(bank[1],front_p) # отрисовка переднего шаблона
            front_mask = front[1] > 0.5

            distances = np.linspace(0, 2, 43)
            rear_ps = np.column_stack((front_p[:2] + distances[:,None] * ray, np.full(len(distances), rear_angle)))
            rear_ps = rear_ps[(np.abs(rear_ps[:, :2]) <= 1).all(1)].astype(np.float32) # перебор подходящих позиций
            rear_layers = np.asarray([clean_render(bank[0], p) for p in rear_ps]) # отрисовка заднего шаблона в каждой допустимой позиции
            rear_masks = rear_layers[:, 1] > 0.5
            fractions = (rear_masks & front_mask).sum((1,2)) / rear_masks.sum((1,2)) # получение k долей перекрытия
            
            errors = np.abs(fractions[:,None] - np.asarray(wanted)) # отклонение полученной доли от заданной
            best = errors.argmin(0)
            if np.all(errors[best, np.arange(len(wanted))] <= 0.05) and (fractions[best] > 0).all():
                break
        else:
            raise RuntimeError()
        
        by_level = dict(zip(wanted,best))
        pattern = rng.normal(size=(SIDE,SIDE)).astype(np.float32) # стандартный гауссов шум

        for fraction, sigma in levels:
            j = by_level[fraction] # индекс задней фигуры
            target = np.stack((rear_layers[j], front)) # сборка двух чистых слоёв
            clean = composite_numpy(target) # наложение фигур
            image = np.clip(clean + sigma * pattern, 0, 1)
            pairs.append(np.stack((bank[0,0], bank[1,0], image))) # яркость заднего и переднего шаблонов и общий кадр
            banks.append(bank) # оба исходных шаблона с яркостью и масками
            positions.append(np.stack((rear_ps[j], front_p))) # эталонная позиция каждой фигуры
            targets.append(target) # отрисовки обеих фигур
            covers.append(front_mask) # силуэт передней маски
            meta.append((i, fraction, sigma, fractions[j]))
    return (np.asarray(pairs,np.float32),
            np.asarray(banks),
            np.asarray(positions),
            np.asarray(targets),
            np.asarray(covers,np.float32)[:,None],
            np.asarray(meta)
    )
