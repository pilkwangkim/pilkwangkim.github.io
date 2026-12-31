# frozen_string_literal: true

require 'digest'
require 'json'

module ArticleLabAssets
  # These articles use their own controls and rendering code. File order is
  # also the order in which the browser loads the scripts.
  STANDALONE = {
    'cache-memory' => {
      styles: %w[cache-memory-article cache-memory],
      scripts: %w[cache-memory]
    },
    'chip-routing' => {
      styles: %w[chip-routing],
      scripts: %w[chip-routing]
    },
    'memory-repair' => {
      styles: %w[memory-repair memory-repair-plus memory-repair-puzzle],
      scripts: %w[memory-repair memory-repair-sram memory-repair-plus memory-repair-puzzle]
    }
  }.freeze

  def self.standalone_assets(source, styles:, scripts:)
    styles = styles.map { |name| "/assets/css/#{name}.css" }
    scripts = scripts.map { |name| "/assets/js/#{name}.js" }
    digest = Digest::SHA256.new
    (styles + scripts).each do |url|
      digest << url << "\0" << File.binread(File.join(source, url)) << "\0"
    end
    { 'styles' => styles, 'scripts' => scripts, 'version' => digest.hexdigest[0, 12] }
  end

  def self.canonical(value)
    case value
    when Hash then value.keys.sort.to_h { |key| [key, canonical(value.fetch(key))] }
    when Array then value.map { |item| canonical(item) }
    else value
    end
  end

  def self.registry_bytes(definitions)
    JSON.generate(canonical(definitions)).b
  end
end

Jekyll::Hooks.register :site, :post_read do |site|
  site.data['standalone_labs'] = ArticleLabAssets::STANDALONE.transform_values do |assets|
    ArticleLabAssets.standalone_assets(site.source, **assets)
  end
  registry = {}
  bundles = {}
  site.data.each do |key, definitions|
    next unless key.start_with?('article_labs_') && definitions.is_a?(Hash)

    definitions.each do |id, definition|
      raise Jekyll::Errors::FatalException, "Duplicate article lab #{id}" if registry.key?(id)
      unless definition.is_a?(Hash) && definition['bundle'].to_s.match?(/\A[a-z][a-z0-9-]*\z/) &&
             %w[en ko].all? { |language| definition.dig('title', language).is_a?(String) }
        raise Jekyll::Errors::FatalException, "Invalid article lab #{id}"
      end

      registry[id] = definition
      bundles[definition['bundle']] = true
    end
  end
  site.data['article_labs'] = registry
  common = %w[assets/css/article-labs.css assets/js/article-labs.js _includes/interactive/article-lab.html]
  content = common.map { |path| path + "\0" + File.binread(File.join(site.source, path)) + "\0" }.join
  site.data['article_labs_version'] = Digest::SHA256.hexdigest(content)[0, 12]
  stylesheets = {}
  site.data['article_lab_bundle_versions'] = bundles.keys.to_h do |bundle|
    path = "assets/js/article-labs-#{bundle}.js"
    raise Jekyll::Errors::FatalException, "Missing article lab bundle #{path}" unless File.file?(File.join(site.source, path))

    definitions = registry.select { |_, definition| definition['bundle'] == bundle }
    styles = definitions.values.filter_map { |definition| definition['stylesheet'] }.uniq
    raise Jekyll::Errors::FatalException, "Conflicting article lab styles for #{bundle}" if styles.length > 1

    stylesheet = styles.first
    if stylesheet
      unless stylesheet.is_a?(String) && stylesheet.match?(%r{\A/assets/css/[a-z0-9-]+\.css\z})
        raise Jekyll::Errors::FatalException, "Invalid article lab stylesheet for #{bundle}"
      end
      stylesheets[bundle] = stylesheet
    end
    dependencies = definitions.values.flat_map { |definition| Array(definition['data']) }.uniq.sort.map do |asset|
      unless asset.is_a?(String) && asset.start_with?('/assets/') && !asset.split('/').include?('..')
        raise Jekyll::Errors::FatalException, "Invalid article lab data path #{asset.inspect}"
      end
      asset + "\0" + File.binread(File.join(site.source, asset.delete_prefix('/'))) + "\0"
    end.join
    style_bytes = stylesheet ? stylesheet + "\0" + File.binread(File.join(site.source, stylesheet.delete_prefix('/'))) + "\0" : ''
    [bundle, Digest::SHA256.hexdigest(content + File.binread(File.join(site.source, path)) + ArticleLabAssets.registry_bytes(definitions) + dependencies + style_bytes)[0, 12]]
  end
  site.data['article_lab_stylesheets'] = stylesheets
  site.posts.docs.each do |post|
    declared = Array(post.data['interactive_labs'])
    declared.each do |bundle|
      raise Jekyll::Errors::FatalException, "Unknown article lab bundle #{bundle} in #{post.relative_path}" unless bundles[bundle]
    end
    post.content.scan(/\{%\s*include\s+interactive\/article-lab\.html\s+id=["']([^"']+)["']/).flatten.each do |id|
      definition = registry[id]
      raise Jekyll::Errors::FatalException, "Unknown article lab #{id} in #{post.relative_path}" unless definition
      unless declared.include?(definition['bundle'])
        raise Jekyll::Errors::FatalException, "Undeclared bundle for #{id} in #{post.relative_path}"
      end
    end
  end
end
