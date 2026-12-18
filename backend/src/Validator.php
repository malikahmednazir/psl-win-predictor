<?php
declare(strict_types=1);

/** Input validation for the REST API. */
final class Validator
{
    public const MAX_FEATURES = 100;

    /**
     * Checks the shape of {"features": {...}} before it is sent to the model service.
     * Which feature names are required is checked by the Flask service (it owns the model).
     * Returns an error message, or null when the body is valid.
     * @param mixed $body decoded JSON body
     */
    public static function predictRequest($body): ?string
    {
        if (!is_array($body) || !isset($body['features']) || !is_array($body['features'])
            || $body['features'] === [] || array_is_list($body['features'])) {
            return 'Send JSON like {"features": {"runs_needed": 40, "wickets_left": 6, ...}}';
        }
        if (count($body['features']) > self::MAX_FEATURES) {
            return 'Too many features (at most ' . self::MAX_FEATURES . ')';
        }
        foreach ($body['features'] as $name => $value) {
            if (!is_int($value) && !is_float($value)) {
                return "Feature '$name' must be a number";
            }
        }
        return null;
    }

    /** A match id is a positive whole number. */
    public static function matchId(string $id): bool
    {
        return ctype_digit($id) && strlen($id) <= 12 && (int) $id > 0;
    }
}
