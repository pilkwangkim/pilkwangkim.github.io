#!/usr/bin/env ruby
# frozen_string_literal: true

require 'jekyll'
require 'tmpdir'
require 'yaml'
require_relative '../_plugins/article-labs'

fixture = { 'z' => ['x', 1], 'a' => { 'ko' => '위상', 'en' => 'Phase →' } }
expected = '{"a":{"en":"Phase →","ko":"위상"},"z":["x",1]}'.b
raise 'Registry serialization must use stable UTF-8 JSON bytes' unless ArticleLabAssets.registry_bytes(fixture) == expected

reverse = lambda do |value|
  case value
  when Hash then value.to_a.reverse.to_h.transform_values { |item| reverse.call(item) }
  when Array then value.map { |item| reverse.call(item) }
  else value
  end
end

registries = Dir.glob(File.expand_path('../_data/article_labs_*.yml', __dir__))
registries.each do |path|
  definitions = YAML.safe_load_file(path)
  original = ArticleLabAssets.registry_bytes(definitions)
  raise "Registry order changed fingerprint bytes: #{path}" unless original == ArticleLabAssets.registry_bytes(reverse.call(definitions))

  changed = Marshal.load(Marshal.dump(definitions))
  changed.values.first.fetch('title')['en'] += ' changed'
  raise "Title change did not affect fingerprint bytes: #{path}" if original == ArticleLabAssets.registry_bytes(changed)
end
puts "PASS stable registry JSON fixture, key-order independence and content sensitivity for #{registries.length} bundles"

Dir.mktmpdir do |root|
  assets = { styles: %w[example example-plus], scripts: %w[example extra example-plus] }
  Dir.mkdir(File.join(root, 'assets'))
  { 'css' => assets[:styles], 'js' => assets[:scripts] }.each do |ext, names|
    Dir.mkdir(File.join(root, 'assets', ext))
    names.each { |name| File.write(File.join(root, 'assets', ext, "#{name}.#{ext}"), name) }
  end
  read_assets = -> { ArticleLabAssets.standalone_assets(root, **assets) }
  original = read_assets.call
  raise 'Unexpected standalone styles' unless original['styles'] == %w[/assets/css/example.css /assets/css/example-plus.css]
  raise 'Unexpected standalone scripts' unless original['scripts'] == %w[/assets/js/example.js /assets/js/extra.js /assets/js/example-plus.js]
  raise 'Unstable standalone version' unless original == read_assets.call

  (original['styles'] + original['scripts']).each do |url|
    path = File.join(root, url)
    content = File.read(path)
    File.write(path, content + ' changed')
    raise "Stale standalone version for #{url}" if original['version'] == read_assets.call['version']

    File.write(path, content)
  end
end
puts 'PASS standalone lab asset order and cache invalidation for each stylesheet and script'
