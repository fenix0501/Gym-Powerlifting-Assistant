import asyncio
import logging
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message, ReplyKeyboardMarkup, KeyboardButton, ReplyKeyboardRemove

# ----------------- НАСТРОЙКИ -----------------
BOT_TOKEN = ""  

MODEL_PATHS = {
    'squat': 'neural_network_SquatKg.pth',    
    'bench': 'neural_network_BenchKg.pth',
    'deadlift': 'linear_regression_DeadliftKg.joblib'
}

# Коэффициенты для уровней подготовки
LEVEL_MULTIPLIERS = {
    'Новичок': 0.35,   
    'Средний': 0.55,
    'Продвинутый': 0.75
}

# ----------------- ОПРЕДЕЛЕНИЕ НЕЙРОСЕТИ -----------------

class PowerliftingNN(nn.Module):
    def __init__(self, input_dim):
        super(PowerliftingNN, self).__init__()
        self.layer1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        x = self.relu1(self.layer1(x))
        x = self.relu2(self.layer2(x))
        x = self.output(x)
        return x

# ----------------- ЗАГРУЗКА МОДЕЛЕЙ -----------------
models = {}
input_dim = 4  

try:
    print("Загрузка моделей...")

    # --- PyTorch модели (squat / bench) ---
    def load_torch_model(path: str) -> nn.Module:
        model = PowerliftingNN(input_dim)
        try:
            state = torch.load(path, map_location="cpu")
            model.load_state_dict(state)
            model.eval()  # режим инференса
            return model
        except FileNotFoundError:
            print(f"⚠️ Файл {path} не найден, используем случайные веса (для теста)")
            model.eval()
            return model

    # --- sklearn модель (deadlift) ---
    def load_joblib_model(path: str):
        try:
            return joblib.load(path)
        except FileNotFoundError:
            print(f"⚠️ Файл {path} не найден. Для deadlift предсказания будут недоступны.")
            return None

    models['squat'] = load_torch_model(MODEL_PATHS['squat'])
    models['bench'] = load_torch_model(MODEL_PATHS['bench'])
    models['deadlift'] = load_joblib_model(MODEL_PATHS['deadlift'])

    print("Модели готовы к работе!")

except Exception as e:
    print(f"КРИТИЧЕСКАЯ ОШИБКА: {e}")

# ----------------- FSM (СОСТОЯНИЯ) -----------------
class UserForm(StatesGroup):

    """
    A form class that defines a series of states for user information collection.
    Inherits from StatesGroup to organize multiple related states.
    """
    sex = State()      # State to store user's sex information
    age = State()      # State to store user's age information
    weight = State()   # State to store user's weight information
    level = State()    # State to store user's fitness/experience level
    goal = State()     # State to store user's fitness goal

# ----------------- КЛАВИАТУРЫ -----------------
kb_sex = ReplyKeyboardMarkup(keyboard=[
    [KeyboardButton(text="Мужской"), KeyboardButton(text="Женский")]
], resize_keyboard=True)

kb_level = ReplyKeyboardMarkup(keyboard=[
    [KeyboardButton(text="Новичок"), KeyboardButton(text="Средний"), KeyboardButton(text="Продвинутый")]
], resize_keyboard=True)

kb_goal = ReplyKeyboardMarkup(keyboard=[
    [KeyboardButton(text="Набор массы"), KeyboardButton(text="Сила"), KeyboardButton(text="Похудение")]
], resize_keyboard=True)

# ----------------- ЛОГИКА БОТА -----------------
dp = Dispatcher()

@dp.message(Command("start"))
async def cmd_start(message: Message, state: FSMContext):
    await message.answer(
        "👋 Привет! Я AI-тренер на базе PyTorch.\n"
        "Я использую нейросети (Neural Networks), чтобы подобрать веса.\n\n"
        "Давай заполним анкету. Твой пол?",
        reply_markup=kb_sex
    )
    await state.set_state(UserForm.sex)

@dp.message(UserForm.sex)
async def process_sex(message: Message, state: FSMContext):
    if message.text not in ["Мужской", "Женский"]:
        await message.answer("Пожалуйста, выбери кнопку ниже.")
        return
    
    sex_code = 'M' if message.text == "Мужской" else 'F'
    await state.update_data(sex=sex_code)
    
    await message.answer("Сколько тебе лет? (Просто число)", reply_markup=ReplyKeyboardRemove())
    await state.set_state(UserForm.age)

@dp.message(UserForm.age)
async def process_age(message: Message, state: FSMContext):
    if not message.text.isdigit():
        await message.answer("Введи возраст числом (например, 25).")
        return
    
    await state.update_data(age=int(message.text))
    await message.answer("Твой вес в кг? (например, 75.5)")
    await state.set_state(UserForm.weight)

@dp.message(UserForm.weight)
async def process_weight(message: Message, state: FSMContext):
    try:
        weight = float(message.text.replace(',', '.'))
    except ValueError:
        await message.answer("Введи вес числом (например, 70.5).")
        return
    
    await state.update_data(weight=weight)
    await message.answer("Твой уровень подготовки?", reply_markup=kb_level)
    await state.set_state(UserForm.level)

@dp.message(UserForm.level)
async def process_level(message: Message, state: FSMContext):
    if message.text not in LEVEL_MULTIPLIERS:
        await message.answer("Выбери уровень кнопкой.")
        return
    
    await state.update_data(level=message.text)
    await message.answer("Твоя цель?", reply_markup=kb_goal)
    await state.set_state(UserForm.goal)

@dp.message(UserForm.goal)
async def process_goal(message: Message, state: FSMContext):
    user_data = await state.get_data()
    goal = message.text
    
    # --- ПОДГОТОВКА ДАННЫХ ДЛЯ НЕЙРОСЕТИ ---
 
    
    is_male = 1.0 if user_data['sex'] == 'M' else 0.0
    
 
    
    features = np.array([
        [user_data['age'], user_data['weight'], is_male, 0.0] 
    ], dtype=np.float32)

    # Превращаем в тензор PyTorch
    input_tensor = torch.tensor(features)
    
    # --- ПРЕДСКАЗАНИЕ (INFERENCE) ---
    try:
        # PyTorch (squat / bench)
        with torch.no_grad():  # Отключаем расчет градиентов для ускорения
            pred_squat = float(models['squat'](input_tensor).item())
            pred_bench = float(models['bench'](input_tensor).item())

        # sklearn / joblib (deadlift)
        if models['deadlift'] is None:
            raise RuntimeError("deadlift-модель не загружена (joblib файл не найден или повреждён)")
        pred_dead = float(models['deadlift'].predict(features)[0])

    except Exception as e:
        await message.answer(f"Ошибка модели: {e}")
        return


    # Корректируем под уровень атлета
    multiplier = LEVEL_MULTIPLIERS[user_data['level']]
    
    work_squat = int(pred_squat * multiplier * 0.8)
    work_bench = int(pred_bench * multiplier * 0.75)
    work_dead = int(pred_dead * multiplier * 0.75)
    
    # Защита от странных значений
    work_squat = max(20, work_squat)
    work_bench = max(20, work_bench)
    work_dead = max(20, work_dead)

    # --- ГЕНЕРАЦИЯ ОТВЕТА ---
    program_text = (
        f"✅ <b>Программа (PyTorch Edition) готова!</b>\n"
        f"👤 {user_data['age']} лет, {user_data['weight']} кг\n"
        f"💪 <b>Твои рабочие веса:</b>\n\n"
        f"1️⃣ <b>Приседания:</b> 3x8-10 — <b>{work_squat} кг</b>\n"
        f"2️⃣ <b>Жим лежа:</b> 3x8-12 — <b>{work_bench} кг</b>\n"
        f"3️⃣ <b>Становая:</b> 3x6-8 — <b>{work_dead} кг</b>\n\n"
        f"<i>⚠️ AI может ошибаться. Начни аккуратно!</i>"
    )

    await message.answer(program_text, parse_mode="HTML", reply_markup=ReplyKeyboardRemove())
    await state.clear()

# ----------------- ЗАПУСК -----------------
async def main():
    bot = Bot(token=BOT_TOKEN)
    print("Бот (PyTorch) запущен!")
    await dp.start_polling(bot)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        print("Бот остановлен")
