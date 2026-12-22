import csv
import json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from data import ANGLE, NOISE, OCC, PAIR_OCC, SEED, SHIFT, digit_banks, figure_bank, samples, pair_samples
from model import PositionNet, compose, loss_components, objective_weights, refine, render
METHODS=('CNN','HIR isotropic')
FIELDS=('iou','hidden_iou','shift_px','angle_deg','mae','residual_drop')
COUNTS=(1200, 48, 60)

def table(path, rows):
    """Запись списка словарей в CSV файл."""
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames = list(rows[0]))
        writer.writeheader()    # Заголовок.
        writer.writerows(rows)  # Строки с данными.

def tensor_data(data):
    """Преобразование эталонных данных в тензоры PyTorch"""
    return tuple(torch.from_numpy(x) for x in data[:5])


def batches(data, batch_size = 48):
    """Последовательность пакетов"""
    return DataLoader(TensorDataset(*data), batch_size=batch_size)


def iou(a, b, region):
    """IoU масок в области"""
    a, b = (a > 0.5) & region,(b > 0.5) & region
    union = (a|b).sum((-2,-1))
    return torch.where(union > 0, (a & b).sum((-2,-1)) / union, torch.nan)


def object_iou(restored,target):
    """IoU полного силуэта"""
    return iou(restored[:,:,1],target[:,:,1],torch.ones_like(target[:,:,1],dtype=torch.bool))


def epoch_stats(model, stream, weights, optimizer=None):
    """Подсчёт суммы метрик за один проход по пакетам."""
    totals = np.zeros(6)# Четыре компонента потерь, общая ошибка и IoU.
    training = optimizer is not None
    with torch.set_grad_enabled(training):
        for pair, bank, truth, target, cover in stream:
            if training:
                optimizer.zero_grad() # Обнуление прошлых градиентов
            p, logits = model(pair) # CNN предсказывает позиции и перекрытие
            parts = loss_components(p, logits, bank, truth, target, cover)# Ошибки позиции, силуэта, яркости и маски преграды.
            loss = parts @ weights
            if training:
                loss.backward() # Вычисление градиента по параметрам сети
                optimizer.step() # Обновление параметров сети
            with torch.no_grad():
                value = object_iou(render(bank, p), target).mean() # Отрисовка объекта по прогнозу пакета.
                batch_stats = np.r_[parts.detach().numpy(), loss.item(), value.item()]
                totals += batch_stats * len(pair)
    return totals


def fit(data, validation, epochs, out):
    """Обучение модели с двумя схемами весов и выбор лучшей по IoU."""
    objects = data[1].shape[1]  # Число объектов
    names = ("geometry", "dice", "intensity", "visibility", "loss", "iou")
    history = []
    choices = []
    for recipe in ("weighted", "equal"):
        torch.manual_seed(SEED)
        model = PositionNet(objects)  # Сеть для одного или двух объектов
        weights = objective_weights(recipe, objects)  # Веса потерь.
        optimizer = torch.optim.Adam(model.parameters(), lr = 0.002)
        stream = DataLoader(
            TensorDataset(*data),
            batch_size = 48, # 48 сцен в пакете.
            shuffle = True,
            generator = torch.Generator().manual_seed(SEED),
        )
        best = -1.0
        for epoch in range(1, epochs + 1):
            train = epoch_stats(model, stream, weights, optimizer) / len(data[0])
            val = epoch_stats(model, batches(validation), weights) / len(validation[0])
            row = dict(
                recipe = recipe, # Название схемы весов.
                epoch = epoch, # Номер эпохи.
                **{f"train_{key}": value for key, value in zip(names, train)},
                **{f"val_{key}": value for key, value in zip(names, val)},
            )
            history.append(row) # Итог эпохи.

            # Лучшее значение на валидации.
            if row["val_iou"] > best:
                best, best_epoch = row["val_iou"], epoch
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            if epoch == 1 or epoch % 5 == 0:
                print(f'{recipe} epoch {epoch}: val IoU {row["val_iou"]:.5f}', flush=True)

        choices.append((best, best_epoch, recipe, state))

    _, epoch, recipe, state = max(choices, key=lambda item: item[0])
    table(out / "training.csv", history)
    model.load_state_dict(state)
    return model.eval(), epoch, recipe


def measure(p, truth, restore, target, cover, drop):
    """Вычисление всех метрик для каждого объекта в пакете."""
    pred = restore[:, :, 1] # Маска востановленного силуэта
    clean = target[:, :, 1] # Маска эталонного силуэта

    whole = object_iou(restore, target)
    region = cover.bool().expand_as(clean).clone()
    if target.shape[1] == 2:
        region[:, 1] = False

    hidden = iou(pred, clean, region).masked_fill( # IoU скрытой части
        ~((clean > 0.5) & region).any((-2, -1)),
        torch.nan,
    )
    # Евклидово расстояние между предсказанным и эталонным сдвигами.
    shift = (p[:, :, :2] - truth[:, :, :2]).norm(dim=2) * SHIFT
    # Абсолютная ошибка нормированного угла в градусах.
    angle = (p[:, :, 2] - truth[:, :, 2]).abs() * (ANGLE * 180 / np.pi)
    # Область оценки яркости.
    support = (pred > 0.5) | (clean > 0.5)
    # Средняя абсолютная ошибка яркости внутри области.
    mae = (((restore[:, :, 0] - target[:, :, 0]).abs() * support).sum((-2, -1))/ support.sum((-2, -1)))

    # Повторение для каждого объекта.
    return torch.stack((whole, hidden, shift, angle, mae, drop[:, None].expand_as(whole)), dim=-1)


@torch.no_grad()  # Запуск модели и подсчёт метрик.
def predict(model, data, config, methods=METHODS, keep_images=False):
    """Сравниваются методы на одних и тех же входных кадрах."""
    numbers = []
    positions = []
    pictures = []
    for pair, bank, truth, target, cover in batches(data, 64): # Пакеты по 64 сцены.
        initial, logits = model(pair) # Исходную позиция CNN перекрытия
        image = pair[:, -1:] # Последний канал - наблюдаемый кадр.
        values = []
        params = []
        layers = []
        for name in methods:
            if name == "CNN":
                p, drop = initial, torch.zeros_like(initial[:, 0, 0])
            else: # Уточнение прогноза по кадру и выбранной конфигурации.
                p, drop = refine(bank, image, logits, initial, **config, search=name != "HIR local")
            restored = render(bank, p) # Отрисовка полных слоёв.
            params.append(p.numpy()) # Сохраняем найденных позиций.
            values.append(measure(p, truth, restored, target, cover, drop).numpy())
            if keep_images:
                layers.append(restored[:, :, 0].numpy()) # Канал яркости каждого восстановленного слоя.
        numbers.append(np.stack(values, axis=1))
        positions.append(np.stack(params, axis=1))

        if keep_images:
            # Наблюдаемый кадр, шаблоны, эталоны и прогнозы.
            pictures.append(np.concatenate((image.numpy(), bank[:, :, 0].numpy(), target[:, :, 0].numpy(), *layers), axis=1))
    return ( # Объединение пакетов по оси сцен.
        np.concatenate(numbers),
        np.concatenate(positions),
        np.concatenate(pictures) if pictures else None,
    )


def tune(model, val, out):
    """Подбор параметров HIR isotropic на валидации."""
    rows = []
    def trial(stage, delta, strength, angular):
        # Число итераций равно 8.
        config = dict(delta = delta, strength = strength, angular = angular, steps = 8)
        m, _, _ = predict(model, val, config, ("HIR isotropic",))
        rows.append(dict(stage=stage, **config, val_iou=m[:, 0, :, 0].mean())) # IoU всех сцен и объектов.
        print(rows[-1], flush=True)
    for delta, strength in product((0.07, 0.15), (0.00003, 0.00030)):
        trial("robust", delta, strength, 0.38)  # Угловой шаг фиксирован.
    best = max(rows, key=lambda x: x["val_iou"]) # Выбор лучшего сочетания параметров.
    for angular in (0.25, 0.50): # Перебор двух угловых шага.
        trial("angular", best["delta"], best["strength"], angular)
    chosen = max(rows, key=lambda x: x["val_iou"])  # Сравнение вариантов
    return {k: chosen[k] for k in ("delta", "strength", "angular", "steps")}


def interval(values):
    """Вычисляется 95% интервал для среднего."""
    rng = np.random.default_rng(SEED)
    indices = rng.integers(len(values), size=(2000, len(values)))
    estimates = values[indices].mean(axis=1) # Среднее в каждой выборке.
    return np.quantile(estimates, [0.025, 0.975], axis=0) # Границы интервала


def record(out, values, positions, pictures, ids, truth, config, epoch, recipe, epochs, levels):
    """Сохраняет результатов теста"""
    k = values.shape[2]  # Число объектов в каждой сцене.
    records = []
    for i, (obj, o, s, actual) in enumerate(ids):
        for m, name in enumerate(METHODS):
            for j in range(k):  # Перебор объектов в сцене.
                tx, ty, ang = positions[i, m, j] * (SHIFT, SHIFT, 60) # Предсказание
                ex, ey, ea = truth[i, j] * (SHIFT, SHIFT, 60) # Эталонные позиции
                records.append(dict(
                    object_id = int(obj), # Индекс исходного шаблона или пары.
                    layer = j + 1, # Номер объекта с 1.
                    occlusion = o, # Заданное перекрытие.
                    noise = s, # Уровень шума.
                    actual = actual, # Фактическое перекрытие.
                    method = name, # Название метода.
                    **dict(zip(FIELDS, values[i, m, j])), # Шесть метрик.
                    tx=tx, ty=ty, angle=ang, # Оценка позиции.
                    true_tx=ex, true_ty=ey, true_angle=ea, # Эталон.
                ))

    roles = ["Все"] + (["Задний", "Передний"] if k == 2 else []) # Для пары считается сводку по всем объектам и по каждому слою отдельно.
    metrics = []
    contrasts = []
    
    raw = values.reshape(-1, 5, 5, 2, k, len(FIELDS)) # Исходник, перекрытие, шум, метод, объект, метрика.

    for j, role in enumerate(roles):
        selected = raw if j == 0 else raw[:, :, :, :, j - 1:j]
        front_only = k == 2 and j == 2  # Выбрана только передняя фигура.
        for m, name in enumerate(METHODS): # Метрики выбранного метода.
            method_values = selected[:, :, :, m]
            if front_only:
                means = [ # Для передней скрытый IoU отсутствует
                    np.nan if f == 1 else method_values[..., f].mean()
                    for f in range(len(FIELDS))
                ]
            else:
                means = np.nanmean(method_values, axis=(0, 1, 2, 3)) # Усреднение по исходникам, перекрытию, шуму и объектам.
            metrics.append(dict(role=role, method=name, **dict(zip(FIELDS, means))))

        for f, field in enumerate(FIELDS[:-1]): # Сравнение всех метрик
            if f == 1 and front_only:
                continue  # Скрытая часть переднего объекта здесь отсутствует.
            d = selected[:, :, :, 1, :, f] - selected[:, :, :, 0, :, f] # Разность результата CNN и результата HIR на тех же кадрах.
            if f == 1:
                d = d[:, 1:] if k == 1 else d[:, :, :, :1] # Для пары остаётся скрытый IoU заднего слоя.
            by_id = np.nanmean(d, axis=(1, 2, 3))# Усреднение условия и слоёв.
            lo, hi = interval(by_id)# Бутстрэп-выборка по исходникам.
            # Сохранение средней разности и границы её интервала.
            contrasts.append(dict(role=role, metric=field, gain=by_id.mean(), ci_low=lo, ci_high=hi))

    base = raw[..., 0].mean(-1) # Полный IoU и усредняется по объектам внутри каждой сцены.
    gain = base[:, :, :, 1] - base[:, :, :, 0] # Выигрыш HIR по IoU для каждого исходника.
    lo, hi = interval(gain) # Интервал для каждой комбинации перекрытия и шума.
    pixels = np.rint(np.clip(pictures, 0, 1) * 255).astype(np.uint8)

    # Сохраняем данные для построения панелей с примерами восстановления.
    np.savez_compressed(
        out / "figures_data.npz",
        pictures = pixels, # Изображения.
        values = values, # Метрики по сценам, методам и объектам.
        ids = ids, # Условия генерации.
        truth = truth, # Эталонные позиции.
        positions = positions, # Предсказанные позиции.
    )
    info = dict(
        seed=SEED,
        objects=COUNTS,  # Число исходников в трёх выборках.
        observations=(COUNTS[0], COUNTS[1] * 9, COUNTS[2] * 25), # На исходник: 1 условие в обучении, 9 в валидации, 25 в тесте.
        epochs=epochs, 
        selected_epoch=epoch, 
        recipe=recipe, # Выбранная схема весов.
        settings=config, # Выбранные параметры HIR.
        # Доля тестовых сцен, где IoU после уточнения повысился.
        win_rate=float((gain > 0).mean()),
        torch=str(torch.__version__),
    )

    # Сохраняем конфигурацию запуска в читаемом JSON.
    (out / "run.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(metrics, flush=True)  # Выводим итоговую сводку в консоль.


def run(dataset, epochs, out):
    """Полный эксперимент на одном наборе данных."""
    out.mkdir(parents=True, exist_ok=True)
    overlap = PAIR_OCC if dataset == "pairs" else OCC
    conditions = (
        None,  # Для обучения генератор выбирает условия случайно.
        # Берём каждое второе значение факторов: 3 × 3 = 9 условий.
        list(product(overlap[::2], NOISE[::2])),
        # Для теста берём все сочетания: 5 × 5 = 25 условий.
        list(product(overlap, NOISE)),
    )

    if dataset == "pairs":
        groups = [
            pair_samples(n, SEED + 300 + i, levels)
            for i, (n, levels) in enumerate(zip(COUNTS, conditions))
        ]
    else:
        if dataset == "gray":
            bank = [figure_bank(n, SEED + 10 * i) for i, n in enumerate(COUNTS)]
        else:
            bank = digit_banks(SEED, COUNTS)
        groups = [
            samples(part, SEED + 100 + i, levels)
            for i, (part, levels) in enumerate(zip(bank, conditions))
        ]
    train, val, test = map(tensor_data, groups) # Перевод массивов трёх выборок в тензоры PyTorch.
    model, epoch, recipe = fit(train, val, epochs, out) # Обучаем CNN и выбор состояние по валидационному IoU.
    config = tune(model, val, out) # Подбор параметров уточнения.
    values, positions, pictures = predict(model, test, config, keep_images=True) # На тесте запуск CNN и HIR isotropic.
    record(
        out, # Папка с результатом.
        values, # Метрики обоих методов.
        positions, # Предсказанные позиции.
        pictures, # Изображения для графиков.
        groups[2][5], # Метаданные тестовых сцен.
        groups[2][2], # Эталонные позиции на тесте.
        config, # Выбранные параметры HIR.
        epoch, # Выбранная эпоха CNN.
        recipe, # Выбранная схема весов.
        epochs, # Число запущенных эпох.
        overlap, # Уровни перекрытия для данного набора.
    )