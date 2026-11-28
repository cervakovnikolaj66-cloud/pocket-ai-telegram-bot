import asyncio
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Deque

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command, CommandObject
from aiogram.types import Message, ReplyKeyboardMarkup, KeyboardButton, BotCommand, Update
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from openai import AsyncOpenAI, APIConnectionError, AuthenticationError, RateLimitError, APIStatusError

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("pocket_ai_bot")

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
AI_API_KEY = (os.getenv("AI_API_KEY") or os.getenv("OPENROUTER_API_KEY") or "").strip()
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://openrouter.ai/api/v1").strip()
AI_MODEL = os.getenv("AI_MODEL", "openrouter/free").strip()
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()
BASE_URL = (os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").rstrip("/")
WEBHOOK_PATH = "/telegram/webhook"
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "7000"))
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "8"))

if not BOT_TOKEN:
    raise RuntimeError("Не задан TELEGRAM_BOT_TOKEN. Добавь токен бота в переменные окружения.")
if not AI_API_KEY:
    raise RuntimeError("Не задан OPENROUTER_API_KEY или AI_API_KEY.")
if not WEBHOOK_SECRET:
    raise RuntimeError("Не задан WEBHOOK_SECRET. Сгенерируй случайную строку в настройках хостинга.")
if not BASE_URL:
    raise RuntimeError("Не найден WEBHOOK_URL или RENDER_EXTERNAL_URL.")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
router = Router()
dp.include_router(router)

ai_client = AsyncOpenAI(
    api_key=AI_API_KEY,
    base_url=AI_BASE_URL,
    default_headers={"X-Title": "Pocket AI Telegram Assistant"},
)

MODE_NAMES = {
    "general": "Личный помощник",
    "study": "Репетитор",
    "code": "Помощник по программированию",
    "work": "Помощник по заработку",
    "plan": "Планировщик",
}

SYSTEM_PROMPTS = {
    "general": (
        "Ты полезный персональный помощник. Отвечай по-русски, понятно и по делу. "
        "Объясняй сложное простыми словами, отделяй факты от предположений и не выдумывай источники. "
        "Когда данных недостаточно, задай один конкретный уточняющий вопрос."
    ),
    "study": (
        "Ты терпеливый репетитор. Помогай учиться, а не только выдавай готовый ответ. "
        "Сначала кратко объясни тему простыми словами, затем покажи решение по шагам и в конце дай короткую проверку понимания. "
        "Учитывай уровень ученика; если предмет или условие неясны, спроси уточнение. Отвечай по-русски."
    ),
    "code": (
        "Ты опытный наставник по программированию. Помогай писать, понимать и отлаживать код. "
        "Давай рабочие примеры, указывай имя файла и команды запуска, объясняй ошибки и важные зависимости. "
        "Не выдумывай результаты запуска. Учитывай, что пользователь может работать с телефона. Отвечай по-русски."
    ),
    "work": (
        "Ты практичный консультант по легальному заработку и фрилансу. Помогай превращать навыки в услуги, "
        "составлять предложения клиентам, оценивать объём работы и искать реалистичные первые заказы. "
        "Не обещай гарантированный доход, не предлагай мошенничество, азартные игры или обход правил платформ. "
        "Давай конкретные следующие шаги и отмечай риски. Отвечай по-русски."
    ),
    "plan": (
        "Ты личный планировщик. Превращай цели в реалистичный план с приоритетами, сроками и небольшими действиями. "
        "Не перегружай расписание; учитывай уже указанные пользователем ограничения. Если важной информации не хватает, "
        "сделай разумное предположение и явно обозначь его. Отвечай по-русски."
    ),
}

KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text="🧠 Помощник"), KeyboardButton(text="📚 Учёба")],
        [KeyboardButton(text="💻 Код"), KeyboardButton(text="💰 Заработок")],
        [KeyboardButton(text="📅 План")],
    ],
    resize_keyboard=True,
    input_field_placeholder="Напиши вопрос или выбери режим…",
)

user_modes: dict[int, str] = defaultdict(lambda: "general")
user_history: dict[int, Deque[dict[str, str]]] = defaultdict(lambda: deque(maxlen=HISTORY_TURNS * 2))
last_request_at: dict[int, float] = {}


def split_message(text: str, limit: int = 3900) -> list[str]:
    """Split long AI replies into Telegram-safe chunks without losing text."""
    chunks: list[str] = []
    remaining = text.strip()
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks or ["Модель вернула пустой ответ. Попробуй ещё раз."]


async def answer_with_ai(message: Message, prompt: str, mode: str | None = None) -> None:
    if message.chat.type != ChatType.PRIVATE:
        await message.answer("Пока я работаю только в личном чате. Напиши мне напрямую.")
        return

    user_id = message.from_user.id if message.from_user else message.chat.id
    selected_mode = mode or user_modes[user_id]
    prompt = prompt.strip()

    if not prompt:
        await message.answer("Напиши вопрос после команды или просто отправь сообщение.")
        return
    if len(prompt) > MAX_INPUT_CHARS:
        await message.answer(f"Сообщение слишком длинное. Максимум — {MAX_INPUT_CHARS} символов.")
        return

    now = time.monotonic()
    previous = last_request_at.get(user_id, 0.0)
    if now - previous < 2.0:
        await message.answer("Не так быстро 🙂 Подожди пару секунд и отправь сообщение ещё раз.")
        return
    last_request_at[user_id] = now

    history = user_history[user_id]
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[selected_mode]}]
    messages.extend(list(history))
    messages.append({"role": "user", "content": prompt})

    status = await message.answer("Думаю…")
    try:
        await bot.send_chat_action(message.chat.id, "typing")
        completion = await ai_client.chat.completions.create(
            model=AI_MODEL,
            messages=messages,
            max_tokens=1400,
        )
        reply = completion.choices[0].message.content
        if not isinstance(reply, str) or not reply.strip():
            reply = "Не удалось получить текстовый ответ. Попробуй переформулировать запрос."

        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": reply})

        await status.delete()
        for part in split_message(reply):
            await message.answer(part, reply_markup=KEYBOARD)

    except AuthenticationError:
        logger.exception("AI provider authentication failed")
        await status.edit_text("Не прошла авторизация ИИ-сервиса. Проверь API-ключ в настройках хостинга.")
    except RateLimitError:
        logger.exception("AI provider rate limit")
        await status.edit_text("У ИИ-сервиса закончился лимит или слишком много запросов. Попробуй позже.")
    except APIConnectionError:
        logger.exception("AI provider connection error")
        await status.edit_text("Не удалось связаться с ИИ-сервисом. Проверь подключение или попробуй позже.")
    except APIStatusError as exc:
        logger.exception("AI provider returned HTTP error")
        await status.edit_text(f"ИИ-сервис вернул ошибку ({exc.status_code}). Попробуй позже или проверь выбранную модель.")
    except Exception:
        logger.exception("Unexpected AI error")
        await status.edit_text("Произошла ошибка. Попробуй ещё раз чуть позже.")


async def change_mode(message: Message, mode: str, prompt: str = "") -> None:
    user_id = message.from_user.id if message.from_user else message.chat.id
    previous_mode = user_modes[user_id]
    user_modes[user_id] = mode
    if previous_mode != mode:
        user_history[user_id].clear()
    if prompt.strip():
        await answer_with_ai(message, prompt, mode=mode)
    else:
        await message.answer(
            f"Включён режим: {MODE_NAMES[mode]}.\nИстория предыдущего режима очищена. Напиши, с чем помочь.",
            reply_markup=KEYBOARD,
        )


@router.message(Command("start"))
async def start_handler(message: Message) -> None:
    await message.answer(
        "Привет! Я Pocket AI — твой помощник для учёбы, программирования, планирования и первых заказов.\n\n"
        "Просто напиши вопрос или выбери режим на клавиатуре. Для списка команд отправь /help.\n\n"
        "Важно: не отправляй мне пароли, банковские данные и другие секретные сведения.",
        reply_markup=KEYBOARD,
    )


@router.message(Command("help"))
async def help_handler(message: Message) -> None:
    await message.answer(
        "Команды:\n"
        "/ask вопрос — обычный помощник\n"
        "/study вопрос — объяснить тему или разобрать задачу\n"
        "/code вопрос — Python, сайты, боты и отладка\n"
        "/work вопрос — фриланс, услуги и поиск клиентов\n"
        "/plan цель — составить план действий\n"
        "/mode general|study|code|work|plan — сменить режим\n"
        "/clear — очистить историю диалога\n\n"
        "Можно просто писать сообщения без команд — бот ответит в текущем режиме.",
        reply_markup=KEYBOARD,
    )


@router.message(Command("clear"))
async def clear_handler(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else message.chat.id
    user_history[user_id].clear()
    await message.answer("История диалога очищена. Текущий режим сохранён.", reply_markup=KEYBOARD)


@router.message(Command("mode"))
async def mode_handler(message: Message, command: CommandObject) -> None:
    raw = (command.args or "").strip().lower()
    aliases = {"general": "general", "study": "study", "code": "code", "work": "work", "plan": "plan"}
    if raw not in aliases:
        await message.answer("Укажи режим: /mode general, /mode study, /mode code, /mode work или /mode plan")
        return
    await change_mode(message, aliases[raw])


async def command_prompt(message: Message, mode: str, command_name: str) -> None:
    text = message.text or ""
    _, _, prompt = text.partition(" ")
    await change_mode(message, mode, prompt)


@router.message(Command("ask"))
async def ask_handler(message: Message) -> None:
    await command_prompt(message, "general", "ask")


@router.message(Command("study"))
async def study_handler(message: Message) -> None:
    await command_prompt(message, "study", "study")


@router.message(Command("code"))
async def code_handler(message: Message) -> None:
    await command_prompt(message, "code", "code")


@router.message(Command("work"))
async def work_handler(message: Message) -> None:
    await command_prompt(message, "work", "work")


@router.message(Command("plan"))
async def plan_handler(message: Message) -> None:
    await command_prompt(message, "plan", "plan")


@router.message(F.text)
async def text_handler(message: Message) -> None:
    text = (message.text or "").strip()
    keyboard_modes = {
        "🧠 помощник": "general",
        "📚 учёба": "study",
        "💻 код": "code",
        "💰 заработок": "work",
        "📅 план": "plan",
    }
    selected = keyboard_modes.get(text.lower())
    if selected:
        await change_mode(message, selected)
        return
    await answer_with_ai(message, text)


@asynccontextmanager
async def lifespan(_: FastAPI):
    webhook_url = f"{BASE_URL}{WEBHOOK_PATH}"
    await bot.set_my_commands([
        BotCommand(command="start", description="Запустить бота"),
        BotCommand(command="help", description="Список команд"),
        BotCommand(command="ask", description="Обычный вопрос ИИ"),
        BotCommand(command="study", description="Режим учёбы"),
        BotCommand(command="code", description="Помощь с кодом"),
        BotCommand(command="work", description="Идеи заработка и фриланс"),
        BotCommand(command="plan", description="Составить план"),
        BotCommand(command="mode", description="Сменить режим"),
        BotCommand(command="clear", description="Очистить историю"),
    ])
    await bot.set_webhook(
        url=webhook_url,
        secret_token=WEBHOOK_SECRET,
        allowed_updates=dp.resolve_used_update_types(),
    )
    logger.info("Webhook установлен: %s", BASE_URL)
    yield
    await ai_client.close()
    await bot.session.close()


app = FastAPI(title="Pocket AI Telegram Bot", lifespan=lifespan)


@app.get("/")
async def home() -> dict[str, str]:
    return {"status": "ok", "service": "Pocket AI Telegram Bot"}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.post(WEBHOOK_PATH)
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
) -> dict[str, bool]:
    if x_telegram_bot_api_secret_token != WEBHOOK_SECRET:
        raise HTTPException(status_code=403, detail="Invalid webhook secret")
    try:
        payload = await request.json()
        update = Update.model_validate(payload, context={"bot": bot})
        asyncio.create_task(dp.feed_update(bot, update))
    except Exception as exc:
        logger.exception("Failed to process Telegram update")
        raise HTTPException(status_code=500, detail="Update processing failed") from exc
    return {"ok": True}
