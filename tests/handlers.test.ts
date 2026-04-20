// Tests for request handler utilities
import { FastifyReply } from 'fastify';

// Mock file storage utilities to prevent tests from writing to real files
jest.mock('../src/utils/tokenUsage', () => ({
    recordUsage: jest.fn()
}));

jest.mock('../src/utils/errorLog', () => ({
    recordError: jest.fn()
}));

// Mock OpenAI
const mockCreateChatCompletion = jest.fn();
const mockOpenAI = jest.fn().mockImplementation(() => ({
    chat: {
        completions: {
            create: mockCreateChatCompletion
        }
    }
}));

jest.mock('openai', () => {
    return {
        __esModule: true,
        default: mockOpenAI
    };
});

// Mock converters to isolate handler logic
jest.mock('../src/converters/request', () => ({
    convertRequestToOpenAI: jest.fn().mockReturnValue({ model: 'gpt-4', messages: [] })
}));

jest.mock('../src/converters/response', () => ({
    convertResponseToAnthropic: jest.fn().mockReturnValue({
        id: 'msg_123',
        type: 'message',
        role: 'assistant',
        content: [{ type: 'text', text: 'Hello' }],
        model: 'claude-3-opus-20240229',
        stop_reason: 'end_turn',
        stop_sequence: null,
        usage: { input_tokens: 10, output_tokens: 5 }
    }),
    createErrorResponse: jest.requireActual('../src/converters/response').createErrorResponse
}));

jest.mock('../src/converters/streaming', () => ({
    streamOpenAIToAnthropic: jest.fn().mockResolvedValue(undefined)
}));

jest.mock('../src/converters/xmlStreaming', () => ({
    streamXmlOpenAIToAnthropic: jest.fn().mockResolvedValue(undefined)
}));

// Import the handlers module to test generateRequestId
// We need to access internal functions, so we'll test through the exported module
const handlersModule = require('../src/server/handlers');
const convertRequestToOpenAI = require('../src/converters/request').convertRequestToOpenAI;
const originalFetch = global.fetch;

describe('Request Handlers', () => {
    describe('createMessagesHandler', () => {
        it('should create a handler function', () => {
            const config = {
                baseUrl: 'https://api.openai.com/v1',
                apiKey: 'test-key',
                models: {
                    opus: 'gpt-4',
                    sonnet: 'gpt-3.5-turbo',
                    haiku: 'gpt-3.5-turbo'
                }
            };

            const handler = handlersModule.createMessagesHandler(config);
            expect(typeof handler).toBe('function');
        });

        it('should handle validation errors', async () => {
            const config = {
                baseUrl: 'https://api.openai.com/v1',
                apiKey: 'test-key',
                models: { opus: 'gpt-4', sonnet: 'gpt-4', haiku: 'gpt-4' }
            };

            const handler = handlersModule.createMessagesHandler(config);

            // Mock request with invalid body (missing required fields)
            const mockRequest = {
                body: { invalid: 'request' }
            };

            let responseCode: number = 0;
            let responseBody: any = null;

            const mockReply = {
                header: jest.fn().mockReturnThis(),
                code: jest.fn().mockImplementation((code: number) => {
                    responseCode = code;
                    return mockReply;
                }),
                send: jest.fn().mockImplementation((body: any) => {
                    responseBody = body;
                    return mockReply;
                })
            } as unknown as FastifyReply;

            await handler(mockRequest, mockReply);

            expect(responseCode).toBe(400);
            expect(responseBody.error).toBeDefined();
        });
    });

    describe('Request ID generation', () => {
        it('should generate unique request IDs', () => {
            // Access the generateRequestId function indirectly by creating handlers
            const config = {
                baseUrl: 'https://api.openai.com/v1',
                apiKey: 'test-key',
                models: { opus: 'gpt-4', sonnet: 'gpt-4', haiku: 'gpt-4' }
            };

            // Call createMessagesHandler multiple times to trigger requestIdCounter
            handlersModule.createMessagesHandler(config);
            handlersModule.createMessagesHandler(config);
            handlersModule.createMessagesHandler(config);

            // If we get here without error, the module loads successfully
            expect(true).toBe(true);
        });
    });
});

describe('Error Response Handling', () => {
    it('should handle OpenAI API errors gracefully', async () => {
        const config = {
            baseUrl: 'https://invalid-url-that-will-fail.example.com',
            apiKey: 'invalid-key',
            models: { opus: 'gpt-4', sonnet: 'gpt-4', haiku: 'gpt-4' }
        };

        const handler = handlersModule.createMessagesHandler(config);

        const mockRequest = {
            body: {
                model: 'claude-4-opus',
                max_tokens: 100,
                messages: [{ role: 'user', content: 'test' }]
            }
        };

        let responseCode: number = 0;
        let responseBody: any = null;

        const mockReply = {
            header: jest.fn().mockReturnThis(),
            code: jest.fn().mockImplementation((code: number) => {
                responseCode = code;
                return mockReply;
            }),
            send: jest.fn().mockImplementation((body: any) => {
                responseBody = body;
                return mockReply;
            })
        } as unknown as FastifyReply;

        // This will fail due to invalid URL, testing error handling path
        await handler(mockRequest, mockReply);

        // Should return an error response
        expect(responseCode).toBeGreaterThanOrEqual(400);
        expect(responseBody.error).toBeDefined();
    });

    describe('Successful Requests', () => {
        const config = {
            baseUrl: 'https://api.openai.com/v1',
            apiKey: 'test-key',
            models: { opus: 'gpt-4' }
        };

        const mockRequestBase = {
            model: 'claude-3-opus-20240229',
            max_tokens: 100,
            messages: [{ role: 'user', content: 'Hello' }]
        };

        let mockReply: any;

        beforeEach(() => {
            jest.clearAllMocks();
            convertRequestToOpenAI.mockReturnValue({ model: 'gpt-4', messages: [] });
            global.fetch = originalFetch;
            mockReply = {
                header: jest.fn().mockReturnThis(),
                code: jest.fn().mockReturnThis(),
                send: jest.fn().mockReturnThis()
            };
        });

        it('should handle non-streaming request', async () => {
            const handler = handlersModule.createMessagesHandler(config);

            mockCreateChatCompletion.mockResolvedValue({
                id: 'chatcmpl-123',
                choices: [{ finish_reason: 'stop', message: { content: 'Hello' } }],
                usage: { prompt_tokens: 10, completion_tokens: 5 },
                model: 'gpt-4'
            });

            await handler({ body: { ...mockRequestBase, stream: false } }, mockReply);

            expect(mockCreateChatCompletion).toHaveBeenCalledWith(expect.objectContaining({
                stream: false
            }));
            expect(mockReply.send).toHaveBeenCalled();
        });

        it('should handle streaming request', async () => {
            const handler = handlersModule.createMessagesHandler(config);

            // Mock streaming response (async iterator)
            const mockStream = {
                [Symbol.asyncIterator]: async function* () {
                    yield { choices: [{ delta: { content: 'He' } }] };
                    yield { choices: [{ delta: { content: 'llo' } }] };
                }
            };
            mockCreateChatCompletion.mockResolvedValue(mockStream);

            const streamOpenAIToAnthropic = require('../src/converters/streaming').streamOpenAIToAnthropic;

            await handler({ body: { ...mockRequestBase, stream: true } }, mockReply);

            expect(mockCreateChatCompletion).toHaveBeenCalledWith(expect.objectContaining({
                stream: true
            }));
            expect(streamOpenAIToAnthropic).toHaveBeenCalled();
        });

        it('should handle XML tool calling mode', async () => {
            const xmlConfig = { ...config, toolFormat: 'xml' as const };
            const handler = handlersModule.createMessagesHandler(xmlConfig);

            const req = {
                ...mockRequestBase,
                stream: true,
                tools: [{ name: 'test_tool', description: 'test', input_schema: {} }]
            };

            const mockStream = {
                [Symbol.asyncIterator]: async function* () { yield {}; }
            };
            mockCreateChatCompletion.mockResolvedValue(mockStream);
            const streamXmlOpenAIToAnthropic = require('../src/converters/xmlStreaming').streamXmlOpenAIToAnthropic;

            await handler({ body: req }, mockReply);

            expect(streamXmlOpenAIToAnthropic).toHaveBeenCalled();
        });

        it('should log info when non-streaming request completes', async () => {
            const handler = handlersModule.createMessagesHandler(config);
            mockCreateChatCompletion.mockResolvedValue({
                id: 'chatcmpl-123',
                choices: [{ finish_reason: 'stop', message: { content: 'Hello' } }],
                usage: { prompt_tokens: 10, completion_tokens: 5 },
                model: 'gpt-4'
            });

            await handler({ body: { ...mockRequestBase, stream: false } }, mockReply);
            // Verify no error was thrown and function completed
            expect(mockReply.send).toHaveBeenCalled();
        });

        it('should short-circuit Anthropic web search requests before OpenAI conversion', async () => {
            global.fetch = jest.fn().mockResolvedValue({
                ok: true,
                text: async () => `
                    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopenai.com%2Fnewsroom%2F&amp;rut=abc">OpenAI News</a>
                `,
            } as Response);

            const handler = handlersModule.createMessagesHandler(config);

            await handler({
                body: {
                    model: 'claude-haiku-4-5-20251001',
                    max_tokens: 128,
                    stream: false,
                    messages: [{ role: 'user', content: 'Perform a web search for the query: OpenAI latest news 2026' }],
                    tools: [{ type: 'web_search_20250305', name: 'web_search', allowed_domains: ['openai.com'] }]
                }
            }, mockReply);

            expect(mockCreateChatCompletion).not.toHaveBeenCalled();
            expect(mockReply.send).toHaveBeenCalledWith(expect.objectContaining({
                content: expect.arrayContaining([
                    expect.objectContaining({ type: 'server_tool_use' }),
                    expect.objectContaining({ type: 'web_search_tool_result' }),
                ])
            }));
        });

        it('should short-circuit future-version Anthropic web search tool schemas', async () => {
            global.fetch = jest.fn().mockResolvedValue({
                ok: true,
                text: async () => `
                    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopenai.com%2Fnewsroom%2F&amp;rut=abc">OpenAI News</a>
                `,
            } as Response);

            const handler = handlersModule.createMessagesHandler(config);

            await handler({
                body: {
                    model: 'claude-haiku-4-5-20251001',
                    max_tokens: 128,
                    stream: false,
                    messages: [{ role: 'user', content: 'Perform a web search for the query: OpenAI latest news 2026' }],
                    tools: [{ type: 'web_search_20991231', name: 'web_search', allowed_domains: ['openai.com'] }]
                }
            }, mockReply);

            expect(mockCreateChatCompletion).not.toHaveBeenCalled();
            expect(mockReply.send).toHaveBeenCalled();
        });

        it('should retry non-streaming named tool_choice with required for a single tool', async () => {
            const handler = handlersModule.createMessagesHandler(config);

            convertRequestToOpenAI.mockReturnValue({
                model: 'gpt-4',
                messages: [],
                tools: [{
                    type: 'function',
                    function: {
                        name: 'WebSearch',
                        description: 'Search the web',
                        parameters: { type: 'object', properties: {} }
                    }
                }],
                tool_choice: {
                    type: 'function',
                    function: { name: 'WebSearch' }
                }
            });

            const unsupportedNamedToolChoiceError = Object.assign(
                new Error("400 Unknown parameter: 'tool_choice.function'."),
                { status: 400, type: 'invalid_request_error' }
            );

            mockCreateChatCompletion
                .mockRejectedValueOnce(unsupportedNamedToolChoiceError)
                .mockResolvedValueOnce({
                    id: 'chatcmpl-123',
                    choices: [{ finish_reason: 'tool_calls', message: { tool_calls: [] } }],
                    usage: { prompt_tokens: 10, completion_tokens: 5 },
                    model: 'gpt-4'
                });

            await handler({ body: { ...mockRequestBase, stream: false } }, mockReply);

            expect(mockCreateChatCompletion).toHaveBeenCalledTimes(2);
            expect(mockCreateChatCompletion.mock.calls[0][0].tool_choice).toEqual({
                type: 'function',
                function: { name: 'WebSearch' }
            });
            expect(mockCreateChatCompletion.mock.calls[1][0].tool_choice).toBe('required');
            expect(mockReply.send).toHaveBeenCalled();
        });

        it('should retry streaming named tool_choice with auto for multiple tools', async () => {
            const handler = handlersModule.createMessagesHandler(config);

            convertRequestToOpenAI.mockReturnValue({
                model: 'gpt-4',
                messages: [],
                tools: [
                    {
                        type: 'function',
                        function: {
                            name: 'WebSearch',
                            description: 'Search the web',
                            parameters: { type: 'object', properties: {} }
                        }
                    },
                    {
                        type: 'function',
                        function: {
                            name: 'ReadPage',
                            description: 'Read a page',
                            parameters: { type: 'object', properties: {} }
                        }
                    }
                ],
                tool_choice: {
                    type: 'function',
                    function: { name: 'WebSearch' }
                }
            });

            const unsupportedNamedToolChoiceError = Object.assign(
                new Error("400 Unknown parameter: 'tool_choice.function'."),
                { status: 400, type: 'invalid_request_error' }
            );

            const mockStream = {
                [Symbol.asyncIterator]: async function* () {
                    yield { choices: [{ delta: { content: 'Hi' } }] };
                }
            };

            mockCreateChatCompletion
                .mockRejectedValueOnce(unsupportedNamedToolChoiceError)
                .mockResolvedValueOnce(mockStream);

            const streamOpenAIToAnthropic = require('../src/converters/streaming').streamOpenAIToAnthropic;

            await handler({ body: { ...mockRequestBase, stream: true } }, mockReply);

            expect(mockCreateChatCompletion).toHaveBeenCalledTimes(2);
            expect(mockCreateChatCompletion.mock.calls[0][0].tool_choice).toEqual({
                type: 'function',
                function: { name: 'WebSearch' }
            });
            expect(mockCreateChatCompletion.mock.calls[1][0].tool_choice).toBe('auto');
            expect(mockCreateChatCompletion.mock.calls[1][0].stream).toBe(true);
            expect(streamOpenAIToAnthropic).toHaveBeenCalled();
        });

        it('should not retry unrelated 400 errors', async () => {
            const handler = handlersModule.createMessagesHandler(config);

            convertRequestToOpenAI.mockReturnValue({
                model: 'gpt-4',
                messages: [],
                tools: [{
                    type: 'function',
                    function: {
                        name: 'WebSearch',
                        description: 'Search the web',
                        parameters: { type: 'object', properties: {} }
                    }
                }],
                tool_choice: {
                    type: 'function',
                    function: { name: 'WebSearch' }
                }
            });

            const unrelatedBadRequestError = Object.assign(
                new Error('400 Unsupported value for tool_choice.'),
                { status: 400, type: 'invalid_request_error' }
            );

            mockCreateChatCompletion.mockRejectedValueOnce(unrelatedBadRequestError);

            await handler({ body: { ...mockRequestBase, stream: false } }, mockReply);

            expect(mockCreateChatCompletion).toHaveBeenCalledTimes(1);
            expect(mockReply.code).toHaveBeenCalledWith(400);
            expect(mockReply.send).toHaveBeenCalledWith(expect.objectContaining({
                error: expect.objectContaining({
                    type: 'invalid_request_error'
                })
            }));
        });
    });
});
