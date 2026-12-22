from itertools import product
import torch
from torch import nn
from torch.nn import functional as F
from data import ANGLE, SHIFT


def render(template, position):
    """Отрисовка каждого объекта"""
    n, k = template.shape[:2]
    image = template.flatten(0, 1) # объединение числа пакетов и объектов в (B*K, 2, H, W)
    x, y, a = position.reshape(-1, 3).unbind(1)
    scale = 2 * SHIFT / (image.shape[-1] - 1) # кооринаты сетки
    x = x * scale # перевод предсказанных сдвигов в координаты сетки
    y = y * scale
    c = (a * ANGLE).cos()
    s = (a * ANGLE).sin()
    affine = torch.stack((c, s, -c*x - s*y, -s, c, s*x - c*y), 1).reshape(-1,2,3) # матрица обратного преобразования
    grid = F.affine_grid(affine, image.shape, align_corners = True) # координаты каждого выходного пикселя
    return F.grid_sample(image, grid, align_corners = True).unflatten(0,(n,k)) # яркость и маска интерполяции


def compose(layers):
    """Сборка общего кадра"""
    if layers.shape[1] == 1:
        return layers[:, 0, :1] # (B, 1, 2, 40, 40) меняется на (B, 1, 40, 40)
    rear, front = layers.unbind(1) # (B, 2, 40, 40)
    return front[:, :1] + (1 - front[:, 1:2]) * rear[:, :1] # объединение двух фигур в один кадр


class PositionNet(nn.Module): # Свёрточная сеть
    def __init__(self, objects):
        super().__init__()
        self.objects = objects
        # извлечение общих признаков
        self.stem=nn.Sequential(nn.Conv2d(objects + 1, 16, 5, padding=2),
                                nn.ReLU(),
                                nn.Conv2d(16, 16, 3, padding=1),
                                nn.ReLU()) # (B, 16, 40, 40)
        # сжатие признаков
        self.encoder=nn.Sequential(nn.Conv2d(16, 24, 3, stride=2, padding=1),
                                   nn.ReLU(),
                                   nn.Conv2d(24, 32, 3, stride=2, padding=1),
                                   nn.ReLU(),
                                   nn.Conv2d(32, 40, 3, stride=2, padding=1),
                                   nn.ReLU()) # (B, 16, 5, 5)
        # оценка сдвига и угла поворота
        self.position=nn.Sequential(nn.Flatten(),
                                    nn.Linear(40 * 5 * 5, 96),
                                    nn.ReLU(),
                                    nn.Linear(96, objects * 3),
                                    nn.Tanh()) # (B, 3*K)
        if objects==1:
            # оценка маски перекрытия
            self.occlusion=nn.Sequential(nn.Conv2d(16, 16, 3, padding=2, dilation=2),
                                         nn.ReLU(),
                                         nn.Conv2d(16, 16, 3, padding=4, dilation=4),
                                         nn.ReLU(),
                                         nn.Conv2d(16, 1, 1)) # (B, 1, 40, 40)

    def forward(self, pair):
        features = self.stem(pair) # вичисление общих признакорв
        position = self.position(self.encoder(features)).reshape(-1, self.objects, 3) # оценка позиции
        return position, self.occlusion(features) if self.objects == 1 else None


def loss_components(position, logits, template, truth, target, cover):
    """Функция потерь"""
    reconstruction = render(template, position)
    geometry = F.smooth_l1_loss(position, truth, beta = 0.2) # сравнение предсказанной позиции с эталонной
    pred = reconstruction[:,:,1] # маска предсказания
    clean = target[:,:,1] # маска силуэта
    support = torch.maximum(pred.detach(), clean) # максимум двух масок
    weight = 0.15 + 0.85 * support # веса пикселей
    intensity=(((reconstruction[:, :, 0] - target[:, :, 0]).abs() * weight).sum((-2, -1))
               /weight.sum((-2, -1))).mean() # взвешанная средняя ошибка яркости
    dice = 1 - (2 * (pred * clean).sum((-2, -1)) + 1e-6)/((pred + clean).sum((-2, -1)) + 1e-6) # ошибка совпадения силуэтов
    visibility = F.binary_cross_entropy_with_logits(logits,cover) if logits is not None else geometry.new_zeros(()) # ошибка предсказания перекрытия
    return torch.stack((geometry, dice.mean(), intensity, visibility))


def objective_weights(name,objects):
    """Веса четырёх потерь в порядке из loss_components"""
    values=[1.0, 0.45, 0.40, 0.30] if name=='weighted' else [1.0, 1.0, 1.0, 1.0] # вклад компонентов
    if objects == 2:
        values[-1] = 0.0
    weights = torch.tensor(values)
    return weights / weights.sum()


def jacobian(template, position):
    """Влияние параметров позиции на пиксели"""
    n, k = position.shape[:2]
    d = 3 * k # 3 параметрна для каждого объекта
    h = 0.003 # шаг
    eye = torch.eye(d, dtype = position.dtype, device = position.device) * h # строки единичной матрицы задают смещение при изменении одного параметра
    offsets = torch.cat((eye, -eye)).reshape(1, 2 * d, k, 3) # изменённые позиции по трём параметрам
    candidates = (position[:,None] + offsets).flatten(0, 1) # создание 2*d пробных позиций  вокруг текущей
    images = compose(render(template.repeat_interleave(2 * d, 0), candidates)).reshape(n, 2 * d, -1) # отрисовка объекта для каждой позиции
    return ((images[:, :d] - images[:, d:]) / (2 * h)).transpose(1,2) # (B, h*W, d)


def pseudo_huber(r, delta):
    """Робастная ошибка яркости"""
    return delta**2 *(torch.sqrt(1 + (r / delta).square()) - 1)


@torch.no_grad()
def refine(template, image, logits, initial, delta, strength, angular=0.38, steps=8, search=True):
    """Уточнение предсказанной позиции"""
    n, k = initial.shape[:2] # (B, K, 3)
    eye = torch.eye(3 * k, device=initial.device, dtype=initial.dtype)
    observed = image.flatten(1)
    weight = 0.55 + 0.45 * observed #веса пикселей
    if logits is not None:
        weight = weight * (0.015 + 0.985 * (1 - logits.sigmoid()).square()).flatten(1)
    weight = weight / weight.sum(1, keepdim=True) # Сумма весов пикселей равна 1

    def residual(p):
        """Ошибка яркости на каждый пиксель"""
        return compose(render(template, p)).flatten(1) - observed
    
    def score(p,r):
        """Сумма робостных ошибок яркости с весами"""
        return (weight * pseudo_huber(r, delta)).sum(1) + 0.5 * strength * (p - initial).square().sum((1,2))
    
    position = initial.clone() # копия прогноза
    r = residual(position)
    best = score(position, r) # лучшее значение цулевой функции
    start = best.clone() # значение до итерационного уточнения
    
    # Локальный перебор вокруг прогноза
    if search:
        for index in range(k):
            center = position.clone()
            for change in product((-0.25, 0.0, 0.25),(-0.25, 0.0, 0.25),(-angular, 0.0 ,angular)): # 27 вариантов смещения
                proposal = center.clone()
                proposal[:, index] = (proposal[:,index] + initial.new_tensor(change)).clamp(-1, 1) # замена параметров объекта index 
                trial = residual(proposal)
                value = score(proposal, trial)
                accept = value < best
                position = torch.where(accept[:, None, None], proposal, position) # замена позиции в сценах с меньшей ошибкой
                r = torch.where(accept[:, None], trial, r) # Сохранение ошибок пикселей
                best = torch.minimum(value, best) # Обновление лучшего значения целевой функции
    
    damping = position.new_full((n,), 0.001)
    for _ in range(steps):
        j = jacobian(template, position) # Якобиан (B, H*W, 3*K)
        w = weight / torch.sqrt(1 + (r / delta).square())
        jt = j.transpose(1,2) # (B, 3*K, H*W)
        matrix = jt @ (w[:, :, None] * j) + (strength + damping[:, None, None]) * eye # Матрица Гаусса-Ньютона
        gradient = (jt @ (w * r)[:, :, None]) + strength * (position - initial).reshape(n, -1, 1) # Градиент отрисовки
        step = torch.linalg.solve(matrix,-gradient).reshape(n, k, 3).clamp(-0.3, 0.3) # (B, K, 3)
        proposal = (position + step).clamp(-1,1) # Пробная позиция
        trial = residual(proposal)
        value = score(proposal,trial)
        accept = value < best
        position = torch.where(accept[:,None,None], proposal, position)
        r = torch.where(accept[:,None], trial, r)
        best = torch.minimum(value, best)
        damping = torch.where(accept, damping * 0.6, damping * 3).clamp(1e-5, 1.0) # Уменьшение шага до 60 %
    return position, start - best
