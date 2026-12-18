<?php
declare(strict_types=1);

/**
 * Talks to the Flask ML service (container "ml") over HTTP.
 * PHP owns the public REST API (routing, validation, CORS); Flask only runs the model.
 *
 *   POST {ML_SERVICE_URL}/predict        {"features": {...}}
 *   GET  {ML_SERVICE_URL}/matches/{id}   win-probability curve of one match
 *   GET  {ML_SERVICE_URL}/model
 *   GET  {ML_SERVICE_URL}/health
 */
final class Inference
{
    public static function serviceUrl(): string
    {
        return rtrim(getenv('ML_SERVICE_URL') ?: 'http://localhost:8000', '/');
    }

    /** @return array{0:int,1:array} [HTTP status (0 = unreachable), decoded JSON] */
    private static function call(string $method, string $path, ?array $body = null, int $timeout = 20): array
    {
        $opts = ['http' => [
            'method' => $method,
            'timeout' => $timeout,
            'ignore_errors' => true,          // keep the body on 4xx/5xx
            'header' => "Accept: application/json\r\n",
        ]];
        if ($body !== null) {
            $opts['http']['header'] .= "Content-Type: application/json\r\n";
            $opts['http']['content'] = json_encode($body, JSON_PRESERVE_ZERO_FRACTION);
        }
        $raw = @file_get_contents(self::serviceUrl() . $path, false, stream_context_create($opts));
        if ($raw === false) {
            return [0, ['error' => 'ML service (Flask) is not reachable']];
        }
        $headers = function_exists('http_get_last_response_headers')
            ? (http_get_last_response_headers() ?? [])
            : ($http_response_header ?? []);
        $status = preg_match('#^HTTP/\S+\s+(\d{3})#', $headers[0] ?? '', $m) ? (int) $m[1] : 0;
        $data = json_decode($raw, true);
        return [$status, is_array($data) ? $data : ['error' => 'ML service returned no valid JSON']];
    }

    /** Map the Flask status to the status PHP sends back. */
    private static function relay(int $status, array $data, string $what): array
    {
        if ($status === 200 || $status === 400 || $status === 404) {
            return [$status, $data];
        }
        error_log("Flask $what failed: status " . $status);
        return [502, $data + ['error' => 'Model service failed']];
    }

    /** @return array{0:int,1:array} [HTTP status to send back, JSON body] */
    public static function predict(array $features): array
    {
        [$status, $data] = self::call('POST', '/predict', ['features' => $features]);
        return self::relay($status, $data, '/predict');
    }

    /** @return array{0:int,1:array} [HTTP status to send back, JSON body] */
    public static function matchCurve(int $id): array
    {
        [$status, $data] = self::call('GET', '/matches/' . $id, null, 30);
        return self::relay($status, $data, '/matches');
    }

    /** Model description from the Flask service ([] if it is down). */
    public static function modelInfo(): array
    {
        [$status, $data] = self::call('GET', '/model', null, 5);
        return $status === 200 ? $data : [];
    }

    public static function serviceUp(): bool
    {
        [$status] = self::call('GET', '/health', null, 3);
        return $status === 200;
    }
}
