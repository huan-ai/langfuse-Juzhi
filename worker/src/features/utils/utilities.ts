import {
  ChatMessage,
  decryptAndParseExtraHeaders,
  fetchLLMCompletion,
  logger,
  type TraceParams,
} from "@langfuse/shared/src/server";
import { ApiError, LLMApiKeySchema, ZodModelConfig } from "@langfuse/shared";
import { prisma } from "@langfuse/shared/src/db";
import { z } from "zod/v4";
import { z as zodV3 } from "zod/v3";
import { ZodSchema as ZodV3Schema } from "zod/v3";
import { decrypt } from "@langfuse/shared/encryption";
import { tokenCount } from "../tokenisation/usage";
import Handlebars from "handlebars";
import * as crypto from "crypto";
import { URL } from "url";

/**
 * Standard error handling for LLM operations
 * Handles common LLM errors like quota limits and throttling with appropriate status codes
 */
async function withLLMErrorHandling<T>(
  operation: () => Promise<T>,
  operationName: string = "LLM operation",
): Promise<T> {
  try {
    return await operation();
  } catch (e) {
    if (
      e instanceof Error &&
      (e.name === "InsufficientQuotaError" || e.name === "ThrottlingException")
    ) {
      throw new ApiError(e.name, 429);
    }
    throw new ApiError(
      `Failed to ${operationName}: ${e}`,
      (e as any)?.response?.status ?? (e as any)?.status,
    );
  }
}

/**
 * Format date string exactly as Python's '%a, %d %b %Y %H:%M:%S GMT'
 */
function getGMTDateString(): string {
  const days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const now = new Date();

  const dayName = days[now.getUTCDay()];
  const day = String(now.getUTCDate()).padStart(2, "0");
  const monthName = months[now.getUTCMonth()];
  const year = now.getUTCFullYear();
  const hours = String(now.getUTCHours()).padStart(2, "0");
  const minutes = String(now.getUTCMinutes()).padStart(2, "0");
  const seconds = String(now.getUTCSeconds()).padStart(2, "0");

  return `${dayName}, ${day} ${monthName} ${year} ${hours}:${seconds} GMT`;
}

/**
 * Generate Juzhi platform HMAC Authorization string
 */
function generateJuzhiAuthHeader(
  requestUrl: string,
  apiKey: string,
  apiSecret: string,
  modelId: string,
  modelSource: string,
  traceId: string,
): string {
  const httpMethod = "POST";
  const httpUrl = requestUrl.replace("ws://", "http://").replace("wss://", "https://");
  const apiKeyKey = "hmac api_key";

  const parsedUrl = new URL(httpUrl);
  const hostname = parsedUrl.hostname;
  const path = parsedUrl.pathname;

  const dateStr = getGMTDateString();
  const requestLine = `${httpMethod} ${path} HTTP/1.1`;

  const signingStr = `host: ${hostname}\ndate: ${dateStr}\n${requestLine}`;

  const signature = crypto
    .createHmac("sha256", apiSecret)
    .update(signingStr)
    .digest("base64");

  const authString =
    `${apiKeyKey}="${apiKey}", algorithm="hmac-sha256", ` +
    `headers="host date request-line", signature="${signature}", ` +
    `modelId="${modelId}", modelSource="${modelSource}", ` +
    `traceId="${traceId}", host="${hostname}", ` +
    `date="${dateStr}", request-line="${requestLine}"`;

  return Buffer.from(authString).toString("base64");
}

export async function callStructuredLLM<T extends ZodV3Schema>(
  jeId: string,
  llmApiKey: z.infer<typeof LLMApiKeySchema>,
  messages: ChatMessage[],
  modelParams: z.infer<typeof ZodModelConfig>,
  provider: string,
  model: string,
  structuredOutputSchema: T,
): Promise<zodV3.infer<T>> {
  return withLLMErrorHandling(async () => {
    // 1. Fetch traceId from the database for HMAC signature
    let traceId = "1qaz2wsx3edc4rfv5tgb6yhn12345672";
    try {
      const job = await prisma.jobExecution.findUnique({
        where: { id: jeId },
        select: { jobInputTraceId: true },
      });
      if (job?.jobInputTraceId) {
        traceId = job.jobInputTraceId;
      }
    } catch (dbError) {
      logger.error("Failed to fetch trace ID from DB for Juzhi Gateway HMAC:", dbError);
    }

    // 2. Parse API Key and API Secret (expected in 'apiKey:apiSecret' format)
    const decryptedSecret = decrypt(llmApiKey.secretKey);
    const separatorIndex = decryptedSecret.indexOf(":");
    let juzhiApiKey = decryptedSecret;
    let juzhiApiSecret = "";

    if (separatorIndex !== -1) {
      juzhiApiKey = decryptedSecret.substring(0, separatorIndex);
      juzhiApiSecret = decryptedSecret.substring(separatorIndex + 1);
    }

    const baseURL = llmApiKey.baseURL || "http://znt-turing-gateway-proxy.jzznet-service:30013/openapi/flames/api/v1/openai/chat";
    const modelId = model || "2c04713c-a4eb-43a1-b977-4afcd856b558";
    const modelSource = "public";

    // 3. Generate the dynamic auth header base64 key
    const authBase64 = generateJuzhiAuthHeader(
      baseURL,
      juzhiApiKey,
      juzhiApiSecret,
      modelId,
      modelSource,
      traceId,
    );

    // 4. Append prompt instructions to guarantee JSON output
    const customPromptInstructions = `\n\nIMPORTANT: You must respond ONLY with a JSON object matching this schema:
{
  "reasoning": "Detailed explanation of the evaluation",
  "score": <numeric score (e.g. 0.0 to 1.0)>
}
Do NOT include any introduction, markdown formatting (like \`\`\`json), or extra text outside the JSON object. Just reply with the raw JSON string.`;

    const patchedMessages = messages.map((msg, index) => {
      if (index === messages.length - 1) {
        return {
          ...msg,
          content: msg.content + customPromptInstructions,
        };
      }
      return msg;
    });

    // 5. Invoke the LLM Gateway
    const { completion } = await fetchLLMCompletion({
      streaming: false,
      apiKey: authBase64, // Inject the dynamically signed key here
      extraHeaders: decryptAndParseExtraHeaders(llmApiKey.extraHeaders),
      baseURL: baseURL,
      messages: patchedMessages,
      modelParams: {
        provider,
        model,
        adapter: llmApiKey.adapter,
        ...modelParams,
      },
      structuredOutputSchema: undefined,
      config: llmApiKey.config,
      maxRetries: 1,
    });

    // 6. Custom Parser (Robust JSON logic)
    const text = typeof completion === "string" ? completion : JSON.stringify(completion);
    let jsonText = text.trim();

    const markdownRegex = /```(?:json)?\s*([\s\S]*?)\s*```/i;
    const match = jsonText.match(markdownRegex);
    if (match) {
      jsonText = match[1].trim();
    }

    let parsed: any;
    try {
      parsed = JSON.parse(jsonText);
    } catch (e) {
      const braceMatch = jsonText.match(/\{[\s\S]*\}/);
      if (braceMatch) {
        parsed = JSON.parse(braceMatch[0]);
      } else {
        throw new Error(`Failed to parse Juzhi LLM response as JSON. Raw text: "${text}"`);
      }
    }

    if (parsed && typeof parsed === "object" && !("score" in parsed) && !("reasoning" in parsed)) {
      const keys = Object.keys(parsed);
      if (keys.length === 1 && typeof parsed[keys[0]] === "object") {
        parsed = parsed[keys[0]];
      }
    }

    let score: any = parsed.score ?? parsed.correctness_score ?? parsed.correctness ?? parsed.value;
    let reasoning: any = parsed.reasoning ?? parsed.comment ?? parsed.explanation ?? parsed.reason;

    if (reasoning === undefined) {
      for (const key of Object.keys(parsed)) {
        if (key !== "score" && typeof parsed[key] === "string") {
          reasoning = parsed[key];
          break;
        }
      }
    }

    if (typeof score === "string") {
      score = parseFloat(score);
    }

    const result = {
      score: score !== undefined && !isNaN(score) ? score : 0,
      reasoning: reasoning !== undefined ? String(reasoning) : "",
    };

    return structuredOutputSchema.parse(result);
  }, "call Juzhi LLM");
}

export async function callLLM(
  llmApiKey: z.infer<typeof LLMApiKeySchema>,
  messages: ChatMessage[],
  modelParams: z.infer<typeof ZodModelConfig>,
  provider: string,
  model: string,
  traceParams?: Omit<TraceParams, "tokenCountDelegate">,
): Promise<string> {
  return withLLMErrorHandling(async () => {
    // 1. Determine traceId
    const traceId = traceParams?.traceId || crypto.randomUUID();

    // 2. Parse API Key and API Secret
    const decryptedSecret = decrypt(llmApiKey.secretKey);
    const separatorIndex = decryptedSecret.indexOf(":");
    let juzhiApiKey = decryptedSecret;
    let juzhiApiSecret = "";

    if (separatorIndex !== -1) {
      juzhiApiKey = decryptedSecret.substring(0, separatorIndex);
      juzhiApiSecret = decryptedSecret.substring(separatorIndex + 1);
    }

    const baseURL = llmApiKey.baseURL || "http://znt-turing-gateway-proxy.jzznet-service:30013/openapi/flames/api/v1/openai/chat";
    const modelId = model || "2c04713c-a4eb-43a1-b977-4afcd856b558";
    const modelSource = "public";

    // 3. Generate dynamic auth base64
    const authBase64 = generateJuzhiAuthHeader(
      baseURL,
      juzhiApiKey,
      juzhiApiSecret,
      modelId,
      modelSource,
      traceId,
    );

    // 4. Invoke LLM Gateway
    const { completion, processTracedEvents } = await fetchLLMCompletion({
      streaming: false,
      apiKey: authBase64,
      extraHeaders: decryptAndParseExtraHeaders(llmApiKey.extraHeaders),
      baseURL: baseURL,
      messages,
      modelParams: {
        provider,
        model,
        adapter: llmApiKey.adapter,
        ...modelParams,
      },
      config: llmApiKey.config,
      traceParams: traceParams
        ? { ...traceParams, tokenCountDelegate: tokenCount }
        : undefined,
      maxRetries: 1,
      throwOnError: false,
    });

    if (traceParams) {
      await processTracedEvents();
    }

    return completion;
  }, "call Juzhi LLM");
}

export function compileHandlebarString(
  handlebarString: string,
  context: Record<string, any>,
): string {
  try {
    const template = Handlebars.compile(handlebarString, { noEscape: true });
    return template(context);
  } catch (error) {
    logger.info("Handlebars compilation error:", error);
    return handlebarString;
  }
}
