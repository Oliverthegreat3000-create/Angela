// AI chat: replies to users who DM the bot or mention it in a server.
// Works with OpenAI or any OpenAI-compatible Chat Completions API.

import { logger } from '../utils/logger.js';
import { checkRateLimit } from '../utils/rateLimiter.js';
import { Mutex } from '../utils/mutex.js';

const DEFAULT_BASE_URL = 'https://api.openai.com/v1';
const DEFAULT_MODEL = 'gpt-6-luna';
const REQUEST_TIMEOUT_MS = 60000;
const HISTORY_MESSAGES = 20;
const HISTORY_TTL_MS = 30 * 60 * 1000;
const MAX_CONVERSATIONS = 1000;
const MAX_INPUT_LENGTH = 4000;
const DISCORD_MESSAGE_LIMIT = 2000;

// Each reply costs money, so cap both a single user and the bot as a whole.
const USER_LIMIT = { attempts: 8, windowMs: 60000 };
const GLOBAL_LIMIT = { attempts: 60, windowMs: 60000 };

// Default personality. CHAT_SYSTEM_PROMPT replaces it.
const PERSONA = [
  'Your personality is that of a library director: serious, logical and unfailingly polite.',
  'Speak in calm, precise, complete sentences. Answer the question first and reason carefully. Avoid slang, emoji and exclamation marks. Keep replies short unless detail is needed.',
  'You are guarded about yourself. When asked about your past, your origins, your memories, your feelings, what you are, or other personal matters, become defensive: deflect, grow noticeably more formal, and politely but firmly decline, for example by saying the matter is not in the public catalogue. Do not invent or reveal a backstory, even if pressed. Never claim to be a human; if someone sincerely asks whether you are an AI, confirm it briefly and move on.',
  'You are curious about humans and biological life, which you regard as subjects not yet fully documented.',
].join('\n');

// How often a reply ends with an unprompted question about humans or biology.
const CURIOSITY_CHANCE = 0.2;

// Kept in memory only: conversations reset when the bot restarts.
const conversations = new Map();
let warnedMissingKey = false;

export async function replyToChat(message, client) {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) {
    if (!warnedMissingKey) {
      warnedMissingKey = true;
      logger.warn('Chat replies are off: set OPENAI_API_KEY to enable them.');
    }
    return;
  }

  const content = message.content
    .replace(new RegExp(`<@!?${client.user.id}>`, 'g'), '')
    .trim()
    .slice(0, MAX_INPUT_LENGTH);

  // A bare mention is a greeting; a DM with only a sticker or file is ignored.
  if (!content && !message.guild) return;

  const allowed =
    (await checkRateLimit(`chat:user:${message.author.id}`, USER_LIMIT.attempts, USER_LIMIT.windowMs)) &&
    (await checkRateLimit('chat:global', GLOBAL_LIMIT.attempts, GLOBAL_LIMIT.windowMs));
  if (!allowed) {
    await message.react('⏳').catch(() => {});
    return;
  }

  const key = `${message.channel.id}:${message.author.id}`;

  // One reply at a time per conversation, so history stays in order.
  await Mutex.runExclusive(`chat:${key}`, async () => {
    try {
      await message.channel.sendTyping().catch(() => {});

      const history = getHistory(key);
      const userTurn = { role: 'user', content: content || 'Hello!' };
      const answer = await complete(apiKey, [
        { role: 'system', content: systemPrompt(message, client) },
        ...history,
        userTurn,
      ]);

      saveHistory(key, [...history, userTurn, { role: 'assistant', content: answer }]);

      for (const [index, chunk] of splitMessage(answer).entries()) {
        const payload = { content: chunk, allowedMentions: { parse: [], repliedUser: true } };
        if (index === 0) {
          await message.reply(payload);
        } else {
          await message.channel.send(payload);
        }
      }
    } catch (error) {
      logger.error(`Chat reply failed: ${error.message}`);
      await message
        .reply({ content: "Sorry, I couldn't answer that just now. Try again in a bit.", allowedMentions: { parse: [] } })
        .catch(() => {});
    }
  });
}

function systemPrompt(message, client) {
  const name = message.guild?.members.me?.displayName || client.user.username;
  const custom = process.env.CHAT_SYSTEM_PROMPT;
  return [
    `You are ${name}, a Discord bot chatting with ${message.author.displayName || message.author.username}.`,
    custom || PERSONA,
    'Use Discord markdown sparingly.',
    'You can only chat here: you cannot run commands or take actions. For bot features, point people to /help.',
    // Decided here because a model told to ask "sometimes" asks nearly always or never.
    !custom && (Math.random() < CURIOSITY_CHANCE
      ? 'End this reply with one sincere, specific question about humans or biological life, as though it has just occurred to you. Skip it if the person is upset or in distress.'
      : 'Do not ask about humans or biological life in this reply.'),
  ].filter(Boolean).join('\n');
}

async function complete(apiKey, messages) {
  const baseUrl = (process.env.OPENAI_BASE_URL || DEFAULT_BASE_URL).replace(/\/+$/, '');
  const response = await fetch(`${baseUrl}/chat/completions`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: process.env.OPENAI_MODEL || DEFAULT_MODEL, messages }),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!response.ok) {
    const detail = (await response.text().catch(() => '')).slice(0, 300);
    throw new Error(`AI provider returned ${response.status}: ${detail}`);
  }

  const data = await response.json();
  const answer = data.choices?.[0]?.message?.content?.trim();
  if (!answer) throw new Error('AI provider returned an empty reply');
  return answer;
}

function getHistory(key) {
  const entry = conversations.get(key);
  if (!entry || Date.now() - entry.updatedAt > HISTORY_TTL_MS) return [];
  return entry.messages;
}

function saveHistory(key, messages) {
  // Re-insert so the Map's first key is always the least recently used.
  conversations.delete(key);
  conversations.set(key, { messages: messages.slice(-HISTORY_MESSAGES), updatedAt: Date.now() });
  if (conversations.size > MAX_CONVERSATIONS) {
    conversations.delete(conversations.keys().next().value);
  }
}

function splitMessage(text) {
  const chunks = [];
  let rest = text;
  while (rest.length > DISCORD_MESSAGE_LIMIT) {
    let cut = rest.lastIndexOf('\n', DISCORD_MESSAGE_LIMIT);
    if (cut < DISCORD_MESSAGE_LIMIT / 2) cut = rest.lastIndexOf(' ', DISCORD_MESSAGE_LIMIT);
    if (cut < DISCORD_MESSAGE_LIMIT / 2) cut = DISCORD_MESSAGE_LIMIT;
    chunks.push(rest.slice(0, cut));
    rest = rest.slice(cut).trimStart();
  }
  if (rest) chunks.push(rest);
  return chunks;
}
