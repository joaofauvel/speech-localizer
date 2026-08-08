from speech_localizer.feed import parse_feed

FIXTURE_RSS = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Example</title>
    <item>
      <guid>episode-1</guid>
      <title>Episode 1</title>
      <pubDate>Tue, 01 Jan 2024 00:00:00 GMT</pubDate>
      <enclosure url="https://example.test/episode-1.mp3" type="audio/mpeg" />
    </item>
  </channel>
</rss>
"""


def test_parse_feed_reads_enclosures():
    episodes = parse_feed(FIXTURE_RSS.encode())
    assert episodes[0].title == "Episode 1"
    assert episodes[0].enclosure_url == "https://example.test/episode-1.mp3"
