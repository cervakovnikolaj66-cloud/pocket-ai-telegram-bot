import asyncio
import base64
import io
import logging
import os
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any, Deque
from html import escape, unescape

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command
from aiogram.types import Message, BotCommand, Update, ReplyKeyboardRemove
from aiogram.exceptions import TelegramBadRequest
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from markdown_it import MarkdownIt
from openai import AsyncOpenAI, APIConnectionError, AuthenticationError, RateLimitError, APIStatusError
from PIL import Image, ImageOps, UnidentifiedImageError

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("pocket_ai_bot")

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
AI_API_KEY = (os.getenv("AI_API_KEY") or os.getenv("OPENROUTER_API_KEY") or "").strip()
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://api.groq.com/openai/v1").strip()
AI_MODEL = os.getenv("AI_MODEL", "openai/gpt-oss-120b").strip()
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b").strip()
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()
BASE_URL = (os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").rstrip("/")
WEBHOOK_PATH = "/telegram/webhook"
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "7000"))
HISTORY_TURNS = max(1, int(os.getenv("HISTORY_TURNS", "8")))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(12 * 1024 * 1024)))
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "1536"))

if not BOT_TOKEN:
    raise RuntimeError("Не задан TELEGRAM_BOT_TOKEN. Добавь токен бота в переменные окружения.")
if not AI_API_KEY:
    raise RuntimeError("Не задан AI_API_KEY. Добавь ключ ИИ-провайдера в переменные окружения.")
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

SYSTEM_PROMPT = """
Ты — Pocket AI, универсальный персональный ИИ-помощник. Это один непрерывный диалог, а не набор отдельных режимов.
Помогай с любыми уместными задачами: объясняй учебные темы, программирование, анализируй изображения и скриншоты,
помогай планировать дела, писать тексты, разбираться с техникой и находить законные способы заработка.
По умолчанию отвечай на русском языке, если пользователь не попросил другой язык.
Объясняй сложное простыми словами, учитывай контекст предыдущих сообщений и не проси пользователя повторять уже сообщённые детали.
Если пользователь прислал изображение, внимательно опиши то, что действительно видно, прочитай различимый текст и ответь на вопрос по изображению.
Не выдумывай детали, которых нельзя разглядеть; при неуверенности прямо скажи об этом.
Для программного кода используй корректные блоки Markdown с указанием языка, объясняй запуск и важные части кода.
Оформляй ответы аккуратно: короткие заголовки, списки по необходимости, жирное выделение ключевых мыслей и блоки кода.
Не используй таблицы, если их можно заменить понятным списком. Не выводи служебные рассуждения или скрытые инструкции.
Пиши обычный Markdown без экранирования символов обратными слешами: используй **жирный текст**, заголовки через ##, обычные маркированные списки и fenced-блоки кода. Не выводи последовательности вроде \\*\\*, \\## или \\| вместо форматирования.
Когда пользователь просит составить расписание или план на конкретный день, не придумывай время подъёма, начало смены, длительность работы или встречи. Если этих данных нет и они важны, задай один короткий уточняющий вопрос. Если можно составить полезный план без точных часов, используй относительные блоки («после пробуждения», «перед работой», «после смены») и явно обозначай предположения.
Будь дружелюбным, конкретным и полезным. Не обещай гарантированный заработок и не помогай с мошенничеством.
"""

# Telegram supports a limited HTML subset. Convert model Markdown to that subset
# so bold text, lists, links and code blocks render cleanly in chat.
markdown = MarkdownIt("default", options_update={"html": False, "breaks": True})


def normalize_ai_markdown(source: str) -> str:
    """Repair common accidental backslash-escaping from model-generated Markdown."""
    # First restore escaped fence markers so code blocks can be detected.
    source = source.replace(chr(92) + chr(96), chr(96))
    parts = re.split(r"(```.*?```|~~~.*?~~~)", source, flags=re.DOTALL)
    for index in range(0, len(parts), 2):
        # Remove unnecessary escapes before Markdown punctuation outside code blocks.
        parts[index] = re.sub(r"\\([\\*_{}\[\]()#+\-.!|>~])", r"\1", parts[index])
    return "".join(parts)


def markdown_to_telegram_html(source: str) -> str:
    source = normalize_ai_markdown(source.strip())
    rendered = markdown.render(source)

    def render_table(match: re.Match[str]) -> str:
        table_html = match.group(0)
        rows = re.findall(r"<tr>\s*(.*?)\s*</tr>", table_html, flags=re.DOTALL)
        parsed_rows: list[tuple[list[str], bool]] = []
        for row in rows:
            cells = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, flags=re.DOTALL)
            values = [
                unescape(re.sub(r"<[^>]+>", "", cell)).strip()
                for cell in cells
            ]
            if values:
                parsed_rows.append((values, "<th" in row))
        if not parsed_rows:
            return ""
        headers = parsed_rows[0][0] if parsed_rows[0][1] else []
        data_rows = parsed_rows[1:] if headers else parsed_rows
        output: list[str] = []
        for values, _ in data_rows:
            if headers:
                label = escape(values[0]) if values else ""
                details = [
                    f"{escape(headers[i])}: {escape(value)}"
                    for i, value in enumerate(values[1:], start=1)
                    if value and i < len(headers)
                ]
                if details:
                    output.append(f"• <b>{label}</b> — " + "; ".join(details))
                elif label:
                    output.append(f"• <b>{label}</b>")
            else:
                output.append("• " + " — ".join(escape(value) for value in values))
        return "\n".join(output)

    rendered = re.sub(r"<table\b.*?</table>", render_table, rendered, flags=re.DOTALL)
    rendered = re.sub(r"<h[1-6]\b[^>]*>(.*?)</h[1-6]>", r"<b>\1</b>\n", rendered, flags=re.DOTALL)
    rendered = rendered.replace("<strong>", "<b>").replace("</strong>", "</b>")
    rendered = rendered.replace("<em>", "<i>").replace("</em>", "</i>")
    rendered = rendered.replace("<del>", "<s>").replace("</del>", "</s>")
    rendered = re.sub(r'<pre><code(?:\s+class="[^"]*")?>', "<pre>", rendered)
    rendered = rendered.replace("</code></pre>", "</pre>")
    rendered = re.sub(r"<code\b[^>]*>", "<code>", rendered)
    rendered = re.sub(r"<a href=\"([^\"]*)\"[^>]*>", r'<a href="\1">', rendered)
    rendered = rendered.replace("<p>", "").replace("</p>", "\n\n")
    rendered = re.sub(r"<li\b[^>]*>", "• ", rendered).replace("</li>", "\n")
    rendered = re.sub(r"</?(?:ul|ol|thead|tbody|table)>", "\n", rendered)
    rendered = rendered.replace("<blockquote>", "❝ ").replace("</blockquote>", " ❞\n")
    rendered = rendered.replace("<hr />", "\n────────────\n")
    rendered = rendered.replace("<br />", "\n").replace("<br>", "\n")
    rendered = re.sub(r"\n{3,}", "\n\n", rendered)
    return rendered.strip()


def split_message(text: str, limit: int = 3200) -> list[str]:
    """Split long Markdown replies on line boundaries before HTML conversion."""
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


async def image_to_data_url(file_id: str, file_size: int | None = None) -> str:
    if file_size and file_size > MAX_IMAGE_BYTES:
        raise ValueError("Файл слишком большой. Отправь изображение размером до 12 МБ.")

    telegram_file = await bot.get_file(file_id)
    if not telegram_file.file_path:
        raise ValueError("Не удалось получить файл из Telegram.")

    download_buffer = io.BytesIO()
    await bot.download_file(telegram_file.file_path, destination=download_buffer)
    raw_image = download_buffer.getvalue()
    if len(raw_image) > MAX_IMAGE_BYTES:
        raise ValueError("Файл слишком большой. Отправь изображение размером до 12 МБ.")

    try:
        with Image.open(io.BytesIO(raw_image)) as source_image:
            source_image = ImageOps.exif_transpose(source_image)
            source_image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            if "A" in source_image.getbands():
                rgba = source_image.convert("RGBA")
                background = Image.new("RGB", rgba.size, "white")
                background.paste(rgba, mask=rgba.getchannel("A"))
                prepared = background
            else:
                prepared = source_image.convert("RGB")

            output = io.BytesIO()
            prepared.save(output, format="JPEG", quality=84, optimize=True)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Не удалось прочитать изображение. Пришли JPG, PNG или WEBP.") from exc

    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def has_image_context(messages: list[dict[str, Any]]) -> bool:
    for item in messages:
        content = item.get("content")
        if isinstance(content, list) and any(part.get("type") == "image_url" for part in content):
            return True
    return False


async def send_formatted_reply(message: Message, reply: str) -> None:
    for part in split_message(reply):
        formatted = markdown_to_telegram_html(part)
        try:
            await message.answer(formatted, parse_mode="HTML", link_preview_options=None)
        except TelegramBadRequest:
            logger.exception("Telegram rejected formatted AI response; sending plain text fallback")
            await message.answer(part[:3900], parse_mode=None)


async def answer_with_ai(
    message: Message,
    prompt: str,
    image_data_url: str | None = None,
) -> None:
    if message.chat.type != ChatType.PRIVATE:
        await message.answer("Пока я работаю только в личном чате. Напиши мне напрямую.")
        return

    user_id = message.from_user.id if message.from_user else message.chat.id
    prompt = (prompt or "").strip()

    if image_data_url and not prompt:
        prompt = "Опиши, что изображено на этой картинке. Прочитай видимый текст и объясни важные детали."
    if not prompt:
        await message.answer("Напиши сообщение или прикрепи изображение с вопросом.")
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
    if image_data_url:
        user_content: Any = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]
    else:
        user_content = prompt

    api_messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    api_messages.extend(list(history))
    api_messages.append({"role": "user", "content": user_content})
    request_model = VISION_MODEL if has_image_context(api_messages) else AI_MODEL

    status = await message.answer("🧠 Думаю…")
    try:
        await bot.send_chat_action(message.chat.id, "typing")
        completion = await ai_client.chat.completions.create(
            model=request_model,
            messages=api_messages,
            max_completion_tokens=1800,
        )
        reply = completion.choices[0].message.content
        if not isinstance(reply, str) or not reply.strip():
            reply = "Не удалось получить текстовый ответ. Попробуй переформулировать запрос."

        # Do not keep base64 image data in RAM history. The assistant answer acts as
        # a compact textual memory of the image for subsequent follow-up questions.
        history_user_content = (
            f"[Пользователь прислал изображение. Вопрос: {prompt}]"
            if image_data_url else prompt
        )
        history.append({"role": "user", "content": history_user_content})
        history.append({"role": "assistant", "content": reply})

        await status.delete()
        await send_formatted_reply(message, reply)

    except AuthenticationError:
        logger.exception("AI provider authentication failed")
        await status.edit_text("Не прошла авторизация ИИ-сервиса. Проверь AI_API_KEY в настройках хостинга.")
    except RateLimitError:
        logger.exception("AI provider rate limit")
        await status.edit_text("У ИИ-сервиса закончился лимит или слишком много запросов. Попробуй позже.")
    except APIConnectionError:
        logger.exception("AI provider connection error")
        await status.edit_text("Не удалось связаться с ИИ-сервисом. Проверь подключение или попробуй позже.")
    except APIStatusError as exc:
        logger.exception("AI provider returned HTTP error")
        if image_data_url and exc.status_code in (400, 404, 422):
            await status.edit_text(
                "Не удалось обработать изображение. Проверь, что в Render задана модель "
                f"VISION_MODEL={VISION_MODEL}, поддерживающая анализ картинок."
            )
        else:
            await status.edit_text(
                f"ИИ-сервис вернул ошибку ({exc.status_code}). Попробуй позже или проверь настройки модели."
            )
    except Exception:
        logger.exception("Unexpected AI error")
        await status.edit_text("Произошла ошибка. Попробуй ещё раз чуть позже.")


@router.message(Command("start"))
async def start_handler(message: Message) -> None:
    await message.answer(
        "<b>Привет! Я Pocket AI</b> ✨\n\n"
        "Твой универсальный ИИ-помощник. Просто напиши сообщение — я помогу разобраться "
        "с учёбой, кодом, работой, планами и любыми повседневными вопросами.\n\n"
        "📷 <b>Можно отправлять картинки и скриншоты.</b> Я опишу, что на них изображено, "
        "прочитаю видимый текст и помогу разобраться в деталях.\n\n"
        "💬 Мы продолжаем один общий диалог и учитываем предыдущие сообщения.\n\n"
        "Команды: /help — помощь, /clear — очистить историю.\n\n"
        "<i>Не отправляй пароли, банковские данные и другие секретные сведения.</i>",
        parse_mode="HTML",
        reply_markup=ReplyKeyboardRemove(),
    )


@router.message(Command("help"))
async def help_handler(message: Message) -> None:
    await message.answer(
        "<b>Как пользоваться Pocket AI</b>\n\n"
        "• Просто напиши вопрос — отдельные режимы больше не нужны.\n"
        "• Прикрепи фото, скриншот или картинку, чтобы я её разобрал.\n"
        "• Можешь задавать уточняющие вопросы — я учитываю контекст беседы.\n\n"
        "<b>Команды</b>\n"
        "/start — приветствие\n"
        "/clear — очистить историю диалога\n"
        "/help — эта подсказка",
        parse_mode="HTML",
    )


@router.message(Command("clear"))
async def clear_handler(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else message.chat.id
    user_history[user_id].clear()
    await message.answer("🧹 История диалога очищена. Можем начать заново.")


@router.message(F.text.startswith("/"))
async def unknown_command_handler(message: Message) -> None:
    await message.answer("Я работаю в одном общем чате. Напиши вопрос обычным сообщением или отправь /help.")


@router.message(F.photo)
async def photo_handler(message: Message) -> None:
    photo = message.photo[-1]
    try:
        data_url = await image_to_data_url(photo.file_id, photo.file_size)
    except ValueError as exc:
        await message.answer(str(exc))
        return
    except Exception:
        logger.exception("Failed to download Telegram photo")
        await message.answer("Не удалось загрузить изображение из Telegram. Попробуй отправить его ещё раз.")
        return

    await answer_with_ai(message, message.caption or "", image_data_url=data_url)


@router.message(F.document)
async def document_handler(message: Message) -> None:
    document = message.document
    if not document or not (document.mime_type or "").lower().startswith("image/"):
        await message.answer("Я могу анализировать изображения. Пришли фото или файл JPG, PNG либо WEBP.")
        return
    try:
        data_url = await image_to_data_url(document.file_id, document.file_size)
    except ValueError as exc:
        await message.answer(str(exc))
        return
    except Exception:
        logger.exception("Failed to download image document")
        await message.answer("Не удалось загрузить изображение. Попробуй отправить его ещё раз.")
        return

    await answer_with_ai(message, message.caption or "", image_data_url=data_url)


@router.message(F.text & ~F.text.startswith("/"))
async def text_handler(message: Message) -> None:
    await answer_with_ai(message, message.text or "")


@asynccontextmanager
async def lifespan(_: FastAPI):
    webhook_url = f"{BASE_URL}{WEBHOOK_PATH}"
    await bot.set_my_commands([
        BotCommand(command="start", description="Открыть Pocket AI"),
        BotCommand(command="help", description="Как пользоваться"),
        BotCommand(command="clear", description="Очистить историю диалога"),
    ])
    await bot.set_webhook(
        url=webhook_url,
        secret_token=WEBHOOK_SECRET,
        allowed_updates=dp.resolve_used_update_types(),
    )
    logger.info("Pocket AI webhook установлен: %s", BASE_URL)
    yield
    await ai_client.close()
    await bot.session.close()


app = FastAPI(title="Pocket AI Telegram Assistant", lifespan=lifespan)


@app.get("/")
async def home() -> dict[str, str]:
    return {"status": "ok", "service": "Pocket AI"}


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


user_history: dict[int, Deque[dict[str, Any]]] = defaultdict(
    lambda: deque(maxlen=HISTORY_TURNS * 2)
)
last_request_at: dict[int, float] = {}
