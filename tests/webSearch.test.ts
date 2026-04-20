// Tests for Anthropic web search compatibility handling
import { handleAnthropicWebSearchRequest, parseDuckDuckGoHtml } from '../src/server/webSearch';

class MockRawResponse {
    public chunks: string[] = [];
    public headers: Record<string, string> = {};
    public ended = false;

    setHeader(name: string, value: string): void {
        this.headers[name] = value;
    }

    write(data: string): void {
        this.chunks.push(data);
    }

    end(): void {
        this.ended = true;
    }

    getEvents(): Array<{ event: string; data: any }> {
        const events: Array<{ event: string; data: any }> = [];
        let currentEvent = '';

        for (const chunk of this.chunks) {
            if (chunk.startsWith('event: ')) {
                currentEvent = chunk.slice(7).trim();
            } else if (chunk.startsWith('data: ')) {
                events.push({
                    event: currentEvent,
                    data: JSON.parse(chunk.slice(6).trim()),
                });
            }
        }

        return events;
    }
}

describe('Anthropic Web Search Compatibility', () => {
    const originalFetch = global.fetch;

    afterEach(() => {
        global.fetch = originalFetch;
        jest.restoreAllMocks();
    });

    it('should parse DuckDuckGo HTML results', () => {
        const html = `
            <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopenai.com%2Fnewsroom%2F&amp;rut=abc">OpenAI News</a>
            <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ftechcrunch.com%2Fstory&amp;rut=def">OpenAI&#x27;s latest update</a>
        `;

        const results = parseDuckDuckGoHtml(html);

        expect(results).toEqual([
            { title: 'OpenAI News', url: 'https://openai.com/newsroom/' },
            { title: 'OpenAI\'s latest update', url: 'https://techcrunch.com/story' },
        ]);
    });

    it('should return a non-streaming Anthropic web search response', async () => {
        global.fetch = jest.fn().mockResolvedValue({
            ok: true,
            text: async () => `
                <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopenai.com%2Fnewsroom%2F&amp;rut=abc">OpenAI News</a>
                <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fignore&amp;rut=def">Ignore Me</a>
            `,
        } as Response);

        const mockReply = {
            send: jest.fn(),
            raw: new MockRawResponse(),
        } as any;

        await handleAnthropicWebSearchRequest({
            model: 'claude-haiku-4-5-20251001',
            max_tokens: 128,
            stream: false,
            messages: [
                { role: 'user', content: 'Perform a web search for the query: OpenAI latest news 2026' },
            ],
            tools: [
                {
                    type: 'web_search_20250305',
                    name: 'web_search',
                    allowed_domains: ['openai.com'],
                } as any,
            ],
        } as any, mockReply);

        expect(mockReply.send).toHaveBeenCalledTimes(1);
        const response = mockReply.send.mock.calls[0][0];

        expect(response.stop_reason).toBe('end_turn');
        expect(response.usage.server_tool_use.web_search_requests).toBe(1);
        expect(response.content[0].type).toBe('server_tool_use');
        expect(response.content[1].type).toBe('web_search_tool_result');
        expect(response.content[1].content).toHaveLength(1);
        expect(response.content[1].content[0].url).toBe('https://openai.com/newsroom/');
    });

    it('should count a search even when no results are found', async () => {
        global.fetch = jest.fn().mockResolvedValue({
            ok: true,
            text: async () => '<html><body>No result anchors</body></html>',
        } as Response);

        const mockReply = {
            send: jest.fn(),
            raw: new MockRawResponse(),
        } as any;

        await handleAnthropicWebSearchRequest({
            model: 'claude-haiku-4-5-20251001',
            max_tokens: 128,
            stream: false,
            messages: [
                { role: 'user', content: 'Perform a web search for the query: site:reddit.com GamsGo review 2026' },
            ],
            tools: [
                {
                    type: 'web_search_20250305',
                    name: 'web_search',
                } as any,
            ],
        } as any, mockReply);

        const response = mockReply.send.mock.calls[0][0];
        expect(response.usage.server_tool_use.web_search_requests).toBe(1);
        expect(response.content[1].content).toEqual([]);
    });

    it('should stream Anthropic web search events', async () => {
        global.fetch = jest.fn().mockResolvedValue({
            ok: true,
            text: async () => `
                <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Freddit.com%2Fr%2Fopenai&amp;rut=abc">Reddit result</a>
            `,
        } as Response);

        const mockRaw = new MockRawResponse();
        const mockReply = {
            raw: mockRaw,
            send: jest.fn(),
        } as any;

        await handleAnthropicWebSearchRequest({
            model: 'claude-haiku-4-5-20251001',
            max_tokens: 128,
            stream: true,
            messages: [
                { role: 'user', content: 'Perform a web search for the query: OpenAI latest news' },
            ],
            tools: [
                {
                    type: 'web_search_20250305',
                    name: 'web_search',
                    allowed_domains: ['reddit.com'],
                } as any,
            ],
        } as any, mockReply);

        const events = mockRaw.getEvents();
        const blockStarts = events.filter(event => event.data.type === 'content_block_start');
        const messageStart = events.find(event => event.data.type === 'message_start');
        const messageDelta = events.find(event => event.data.type === 'message_delta');

        expect(mockRaw.headers['Content-Type']).toBe('text/event-stream');
        expect(messageStart?.data.message.usage.server_tool_use.web_search_requests).toBe(1);
        expect(blockStarts[0].data.content_block.type).toBe('server_tool_use');
        expect(blockStarts[1].data.content_block.type).toBe('web_search_tool_result');
        expect(blockStarts[1].data.content_block.content[0].url).toBe('https://reddit.com/r/openai');
        expect(messageDelta?.data.usage.server_tool_use.web_search_requests).toBe(1);
        expect(mockRaw.ended).toBe(true);
    });
});
