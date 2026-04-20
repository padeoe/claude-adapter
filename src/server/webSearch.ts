import { randomUUID } from 'crypto';
import { FastifyReply } from 'fastify';
import { AnthropicMessageRequest } from '../types/anthropic';

const WEB_SEARCH_TOOL_TYPE_PREFIX = 'web_search_';
const WEB_SEARCH_TOOL_NAME = 'web_search';
const DUCKDUCKGO_HTML_ENDPOINT = 'https://html.duckduckgo.com/html/';
const DEFAULT_MAX_RESULT_COUNT = 8;
const DEFAULT_SEARCH_COUNT = 1;
const DEFAULT_USER_AGENT =
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36';

interface AnthropicWebSearchTool {
    type: string;
    name?: string;
    allowed_domains?: string[] | null;
    blocked_domains?: string[] | null;
    max_uses?: number | null;
}

interface SearchHit {
    title: string;
    url: string;
}

interface SearchRun {
    query: string;
    allowedDomains: string[];
    blockedDomains: string[];
    hits: SearchHit[];
    errorCode?: 'unavailable';
}

interface ServerToolUseBlock {
    type: 'server_tool_use';
    id: string;
    name: 'web_search';
    input: Record<string, unknown>;
}

interface WebSearchResultBlock {
    type: 'web_search_result';
    title: string;
    url: string;
    encrypted_content: string;
    page_age: string | null;
}

interface WebSearchToolResultBlock {
    type: 'web_search_tool_result';
    tool_use_id: string;
    content:
        | WebSearchResultBlock[]
        | {
            type: 'web_search_tool_result_error';
            error_code: 'unavailable';
        };
}

type WebSearchResponseBlock = ServerToolUseBlock | WebSearchToolResultBlock;

interface ResolvedSearchRun {
    toolUseId: string;
    query: string;
    allowedDomains: string[];
    blockedDomains: string[];
    hits: SearchHit[];
    errorCode?: 'unavailable';
}

function isAnthropicWebSearchTool(tool: unknown): tool is AnthropicWebSearchTool {
    return typeof tool === 'object'
        && tool !== null
        && typeof (tool as any).type === 'string'
        && (tool as any).type.startsWith(WEB_SEARCH_TOOL_TYPE_PREFIX)
        && (
            (tool as any).name === undefined
            || (tool as any).name === WEB_SEARCH_TOOL_NAME
        );
}

function normalizeDomain(domain: string): string {
    return domain
        .trim()
        .toLowerCase()
        .replace(/^https?:\/\//, '')
        .replace(/^www\./, '')
        .replace(/\/.*$/, '');
}

function domainMatches(hostname: string, domainRule: string): boolean {
    const normalizedHost = normalizeDomain(hostname);
    const normalizedRule = normalizeDomain(domainRule);
    return normalizedHost === normalizedRule || normalizedHost.endsWith(`.${normalizedRule}`);
}

function extractMessageText(content: unknown): string {
    if (typeof content === 'string') {
        return content;
    }

    if (!Array.isArray(content)) {
        return '';
    }

    return content
        .filter((block): block is { type: string; text: string } =>
            typeof block === 'object'
            && block !== null
            && (block as any).type === 'text'
            && typeof (block as any).text === 'string')
        .map(block => block.text)
        .join('\n');
}

function extractRequestedQuery(request: AnthropicMessageRequest): string {
    const lastUserMessage = [...request.messages].reverse().find(message => message.role === 'user');
    const text = extractMessageText(lastUserMessage?.content).trim();
    const prefix = 'Perform a web search for the query:';

    if (text.startsWith(prefix)) {
        return text.slice(prefix.length).trim().replace(/^["']|["']$/g, '');
    }

    return text;
}

function buildSearchRuns(request: AnthropicMessageRequest, tool: AnthropicWebSearchTool): SearchRun[] {
    const query = extractRequestedQuery(request);
    const allowedDomains = (tool.allowed_domains || []).map(normalizeDomain).filter(Boolean);
    const blockedDomains = (tool.blocked_domains || []).map(normalizeDomain).filter(Boolean);
    const maxUses = Math.max(tool.max_uses ?? DEFAULT_SEARCH_COUNT, 1);

    if (allowedDomains.length > 0) {
        return allowedDomains.slice(0, maxUses).map(domain => ({
            query: `${query} site:${domain}`.trim(),
            allowedDomains: [domain],
            blockedDomains,
            hits: [],
        }));
    }

    return [{
        query,
        allowedDomains,
        blockedDomains,
        hits: [],
    }];
}

function decodeHtmlEntities(text: string): string {
    return text
        .replace(/&amp;/g, '&')
        .replace(/&quot;/g, '"')
        .replace(/&#39;|&#x27;/g, '\'')
        .replace(/&lt;/g, '<')
        .replace(/&gt;/g, '>')
        .replace(/&#x2F;/g, '/');
}

function stripTags(text: string): string {
    return text.replace(/<[^>]+>/g, '');
}

function decodeDuckDuckGoRedirect(rawUrl: string): string | null {
    try {
        const decodedUrl = rawUrl.startsWith('//') ? `https:${rawUrl}` : rawUrl;
        const url = new URL(decodedUrl);
        const target = url.searchParams.get('uddg');
        if (target) {
            return decodeURIComponent(target);
        }
        return decodedUrl;
    } catch {
        return null;
    }
}

export function parseDuckDuckGoHtml(html: string): SearchHit[] {
    const matches = html.matchAll(/class="result__a" href="([^"]+)"[^>]*>(.*?)<\/a>/gms);
    const hits: SearchHit[] = [];
    const seenUrls = new Set<string>();

    for (const match of matches) {
        const targetUrl = decodeDuckDuckGoRedirect(match[1]);
        if (!targetUrl || seenUrls.has(targetUrl)) {
            continue;
        }

        const title = decodeHtmlEntities(stripTags(match[2]).trim());
        if (!title) {
            continue;
        }

        seenUrls.add(targetUrl);
        hits.push({ title, url: targetUrl });
    }

    return hits;
}

async function fetchDuckDuckGoHtml(query: string): Promise<string> {
    const searchUrl = `${DUCKDUCKGO_HTML_ENDPOINT}?q=${encodeURIComponent(query)}`;
    const response = await fetch(searchUrl, {
        headers: {
            'User-Agent': DEFAULT_USER_AGENT,
        },
    });

    if (!response.ok) {
        throw new Error(`DuckDuckGo search failed with HTTP ${response.status}`);
    }

    return response.text();
}

function filterSearchHits(
    hits: SearchHit[],
    allowedDomains: string[],
    blockedDomains: string[],
): SearchHit[] {
    return hits.filter(hit => {
        try {
            const hostname = new URL(hit.url).hostname;

            if (allowedDomains.length > 0 && !allowedDomains.some(domain => domainMatches(hostname, domain))) {
                return false;
            }

            if (blockedDomains.some(domain => domainMatches(hostname, domain))) {
                return false;
            }

            return true;
        } catch {
            return false;
        }
    });
}

async function executeSearchRuns(searchRuns: SearchRun[]): Promise<ResolvedSearchRun[]> {
    const resolvedRuns: ResolvedSearchRun[] = [];

    for (const run of searchRuns) {
        try {
            const html = await fetchDuckDuckGoHtml(run.query);
            const parsedHits = parseDuckDuckGoHtml(html);
            const filteredHits = filterSearchHits(parsedHits, run.allowedDomains, run.blockedDomains)
                .slice(0, DEFAULT_MAX_RESULT_COUNT);

            resolvedRuns.push({
                toolUseId: `srvtoolu_${randomUUID().replace(/-/g, '').slice(0, 24)}`,
                query: run.query,
                allowedDomains: run.allowedDomains,
                blockedDomains: run.blockedDomains,
                hits: filteredHits,
            });
        } catch {
            resolvedRuns.push({
                toolUseId: `srvtoolu_${randomUUID().replace(/-/g, '').slice(0, 24)}`,
                query: run.query,
                allowedDomains: run.allowedDomains,
                blockedDomains: run.blockedDomains,
                hits: [],
                errorCode: 'unavailable',
            });
        }
    }

    return resolvedRuns;
}

function buildResponseBlocks(searchRuns: ResolvedSearchRun[]): WebSearchResponseBlock[] {
    const blocks: WebSearchResponseBlock[] = [];

    for (const run of searchRuns) {
        blocks.push({
            type: 'server_tool_use',
            id: run.toolUseId,
            name: 'web_search',
            input: {
                query: run.query,
                allowed_domains: run.allowedDomains,
                blocked_domains: run.blockedDomains,
            },
        });

        blocks.push({
            type: 'web_search_tool_result',
            tool_use_id: run.toolUseId,
            content: run.errorCode
                ? {
                    type: 'web_search_tool_result_error',
                    error_code: run.errorCode,
                }
                : run.hits.map(hit => ({
                    type: 'web_search_result',
                    title: hit.title,
                    url: hit.url,
                    encrypted_content: '',
                    page_age: null,
                })),
        });
    }

    return blocks;
}

function sendSSE(data: any, raw: NodeJS.WritableStream): void {
    raw.write(`event: ${data.type}\n`);
    raw.write(`data: ${JSON.stringify(data)}\n\n`);
}

function streamSearchRuns(
    raw: NodeJS.WritableStream,
    messageId: string,
    model: string,
    searchRuns: ResolvedSearchRun[],
): void {
    sendSSE({
        type: 'message_start',
        message: {
            id: messageId,
            type: 'message',
            role: 'assistant',
            content: [],
            model,
            stop_reason: null,
            stop_sequence: null,
            usage: {
                input_tokens: 0,
                output_tokens: 0,
                cache_read_input_tokens: 0,
                server_tool_use: {
                    web_search_requests: searchRuns.length,
                    web_fetch_requests: 0,
                },
            },
        },
    }, raw);

    let index = 0;

    for (const run of searchRuns) {
        sendSSE({
            type: 'content_block_start',
            index,
            content_block: {
                type: 'server_tool_use',
                id: run.toolUseId,
                name: 'web_search',
                input: {},
            },
        }, raw);

        sendSSE({
            type: 'content_block_delta',
            index,
            delta: {
                type: 'input_json_delta',
                partial_json: JSON.stringify({
                    query: run.query,
                    allowed_domains: run.allowedDomains,
                    blocked_domains: run.blockedDomains,
                }),
            },
        }, raw);

        sendSSE({
            type: 'content_block_stop',
            index,
        }, raw);

        index++;

        sendSSE({
            type: 'content_block_start',
            index,
            content_block: {
                type: 'web_search_tool_result',
                tool_use_id: run.toolUseId,
                content: run.errorCode
                    ? {
                        type: 'web_search_tool_result_error',
                        error_code: run.errorCode,
                    }
                    : run.hits.map(hit => ({
                        type: 'web_search_result',
                        title: hit.title,
                        url: hit.url,
                        encrypted_content: '',
                        page_age: null,
                    })),
            },
        }, raw);

        sendSSE({
            type: 'content_block_stop',
            index,
        }, raw);

        index++;
    }

    sendSSE({
        type: 'message_delta',
        delta: {
            stop_reason: 'end_turn',
            stop_sequence: null,
        },
        usage: {
            output_tokens: 0,
            cache_read_input_tokens: 0,
            server_tool_use: {
                web_search_requests: searchRuns.length,
                web_fetch_requests: 0,
            },
        },
    }, raw);

    sendSSE({ type: 'message_stop' }, raw);
    raw.end();
}

export function isAnthropicWebSearchRequest(request: AnthropicMessageRequest): boolean {
    return Array.isArray(request.tools) && request.tools.some(isAnthropicWebSearchTool);
}

export async function handleAnthropicWebSearchRequest(
    request: AnthropicMessageRequest,
    reply: FastifyReply,
): Promise<void> {
    const webSearchTool = request.tools?.find(isAnthropicWebSearchTool) as AnthropicWebSearchTool | undefined;
    if (!webSearchTool) {
        throw new Error('Anthropic web search request did not include a web_search tool');
    }

    const searchRuns = await executeSearchRuns(buildSearchRuns(request, webSearchTool));
    const messageId = `msg_${Date.now().toString(36)}`;

    if (request.stream) {
        const raw = reply.raw;
        raw.setHeader('Content-Type', 'text/event-stream');
        raw.setHeader('Cache-Control', 'no-cache');
        raw.setHeader('Connection', 'keep-alive');
        raw.setHeader('X-Accel-Buffering', 'no');
        streamSearchRuns(raw, messageId, request.model, searchRuns);
        return;
    }

    reply.send({
        id: messageId,
        type: 'message',
        role: 'assistant',
        content: buildResponseBlocks(searchRuns),
        model: request.model,
        stop_reason: 'end_turn',
        stop_sequence: null,
        usage: {
            input_tokens: 0,
            output_tokens: 0,
            cache_read_input_tokens: 0,
            server_tool_use: {
                web_search_requests: searchRuns.length,
                web_fetch_requests: 0,
            },
        },
    });
}
