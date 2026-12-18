<?php
declare(strict_types=1);

/** Reads the CSV files in data/ and serves them as JSON (match list and research tables). */
final class Results
{
    public const TABLES = [
        'models' => 'e2_four_models.csv',            // E2: 2 paper models + 2 new models, IPL and PSL
        'novelty' => 'e3_novelty_psl_rolling.csv',   // E3: S1-S4 settings, PSL test seasons 2021-2026
    ];
    public const MATCHES = 'psl_2026_matches.csv';   // PSL 2026 matches, never seen in training

    public static function dataDir(): string
    {
        return getenv('DATA_DIR') ?: dirname(__DIR__) . '/data';
    }

    /** @return array<int, array<string, string>>|null */
    public static function table(string $name): ?array
    {
        return isset(self::TABLES[$name]) ? self::readCsv(self::TABLES[$name]) : null;
    }

    /** PSL 2026 matches sorted by date; id is returned as a number. */
    public static function matches(): ?array
    {
        $rows = self::readCsv(self::MATCHES);
        if ($rows === null) {
            return null;
        }
        foreach ($rows as &$r) {
            $r['id'] = (int) $r['id'];
        }
        unset($r);
        usort($rows, fn(array $a, array $b): int => strcmp($a['date'], $b['date']));
        return $rows;
    }

    /** @return array<int, array<string, string>>|null */
    private static function readCsv(string $file): ?array
    {
        $fh = @fopen(self::dataDir() . '/' . $file, 'r');
        if ($fh === false) {
            return null;
        }
        $header = fgetcsv($fh, null, ',', '"', '\\');
        $rows = [];
        while (($r = fgetcsv($fh, null, ',', '"', '\\')) !== false) {
            if ($header !== false && count($r) === count($header)) {
                $rows[] = array_combine($header, $r);
            }
        }
        fclose($fh);
        return $rows;
    }
}
