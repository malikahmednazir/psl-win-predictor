<?php
declare(strict_types=1);

/**
 * Unit tests for the PHP API (no framework needed).
 *   php backend/tests/php/run_tests.php            -> exit code 0 when all pass
 * Tests that need the Flask ML service run only when RUN_MODEL_TESTS=1
 * (ML_SERVICE_URL points to it, default http://localhost:8000).
 */
require_once __DIR__ . '/../../src/Validator.php';
require_once __DIR__ . '/../../src/Inference.php';
require_once __DIR__ . '/../../src/Results.php';
require_once __DIR__ . '/../../src/Http.php';

$failed = 0;
$passed = 0;
function check(string $name, bool $ok): void
{
    global $failed, $passed;
    $ok ? $passed++ : $failed++;
    echo ($ok ? "  PASS  " : "  FAIL  ") . $name . PHP_EOL;
}

echo "Validator" . PHP_EOL;
check('valid features accepted', Validator::predictRequest(['features' => ['runs_needed' => 40, 'rr_gap' => -1.5]]) === null);
check('missing body rejected', Validator::predictRequest(null) !== null);
check('missing features rejected', Validator::predictRequest([]) !== null);
check('empty features rejected', Validator::predictRequest(['features' => []]) !== null);
check('list instead of object rejected', Validator::predictRequest(['features' => [1, 2, 3]]) !== null);
check('text value rejected', Validator::predictRequest(['features' => ['runs_needed' => 'many']]) !== null);
check('too many features rejected', Validator::predictRequest(['features' => array_fill_keys(range('a', 'z'), 1) + array_fill_keys(array_map(fn($i) => "f$i", range(1, 80)), 1)]) !== null);
check('match id 1527552 valid', Validator::matchId('1527552'));
check('match id abc invalid', !Validator::matchId('abc'));
check('match id 0 invalid', !Validator::matchId('0'));

echo "ML service client" . PHP_EOL;
putenv('ML_SERVICE_URL=http://ml:8000/');
check('service url from env, trailing slash removed', Inference::serviceUrl() === 'http://ml:8000');
putenv('ML_SERVICE_URL=http://127.0.0.1:9');      // nothing listens on port 9
[$downCode, $downBody] = Inference::predict(['runs_needed' => 10]);
check('unreachable service gives 502', $downCode === 502);
check('unreachable service gives an error message', isset($downBody['error']));
check('model info empty when service is down', Inference::modelInfo() === []);
putenv('ML_SERVICE_URL');

echo "Data files" . PHP_EOL;
$matches = Results::matches();
check('PSL 2026 match list has 43 matches', is_array($matches) && count($matches) === 43);
check('matches sorted by date', is_array($matches) && $matches[0]['date'] <= end($matches)['date']);
check('match id is a number', is_array($matches) && is_int($matches[0]['id']));
check('models table has 16 rows', count(Results::table('models') ?? []) === 16);
check('novelty table has rows', count(Results::table('novelty') ?? []) >= 100);
check('unknown table returns null', Results::table('nope') === null);

echo "CORS" . PHP_EOL;
check('dashboard origin allowed', in_array('http://localhost:4201', Http::allowedOrigins(), true));
check('other origin not allowed', !in_array('http://evil.example', Http::allowedOrigins(), true));

if (getenv('RUN_MODEL_TESTS') === '1') {
    echo "Flask ML service (" . Inference::serviceUrl() . ")" . PHP_EOL;
    check('service is up', Inference::serviceUp());
    $info = Inference::modelInfo();
    check('model has 38 features', ($info['n_features'] ?? 0) === 38);
    $id = $matches[0]['id'];
    [$c1, $r1] = Inference::matchCurve($id);
    check('match curve returned', $c1 === 200 && ($r1['balls'] ?? 0) > 0);
    check('probabilities between 0 and 1', $c1 === 200 && min(array_column($r1['curve'], 'win_probability')) >= 0
          && max(array_column($r1['curve'], 'win_probability')) <= 1);
    [$c2] = Inference::matchCurve(1);
    check('unknown match gives 404', $c2 === 404);
    [$c3, $r3] = Inference::predict(['runs_needed' => 10]);
    check('missing features give 400 from Flask', $c3 === 400 && isset($r3['missing']));
}

echo PHP_EOL . "$passed passed, $failed failed" . PHP_EOL;
exit($failed === 0 ? 0 : 1);
