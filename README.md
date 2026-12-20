# Chirpy Starter

[![Gem Version](https://img.shields.io/gem/v/jekyll-theme-chirpy)][gem]&nbsp;
[![GitHub license](https://img.shields.io/github/license/cotes2020/chirpy-starter.svg?color=blue)][mit]

When installing the [**Chirpy**][chirpy] theme through [RubyGems.org][gem], Jekyll can only read files in the folders
`_data`, `_layouts`, `_includes`, `_sass` and `assets`, as well as a small part of options of the `_config.yml` file
from the theme's gem. If you have ever installed this theme gem, you can use the command
`bundle info --path jekyll-theme-chirpy` to locate these files.

The Jekyll team claims that this is to leave the ball in the user’s court, but this also results in users not being
able to enjoy the out-of-the-box experience when using feature-rich themes.

To fully use all the features of **Chirpy**, you need to copy the other critical files from the theme's gem to your
Jekyll site. The following is a list of targets:

```shell
.
├── _config.yml
├── _plugins
├── _tabs
└── index.html
```

To save you time, and also in case you lose some files while copying, we extract those files/configurations of the
latest version of the **Chirpy** theme and the [CD][CD] workflow to here, so that you can start writing in minutes.

## Usage

For local click-to-edit writing in the actual blog layout, run `./tools/edit.sh`.
The Metadata panel also edits tags, categories, topic, series, publication date and language.
Tables & equations opens cell-by-cell table editing and LaTeX previews for inline and display equations.
See [the local editor guide](docs/local-editor.md) for saving, undo and protected content.

Check out the [theme's docs](https://github.com/cotes2020/jekyll-theme-chirpy/wiki).

## Git tracking

Published articles in `_posts/`, their images and notebooks in `assets/`, reusable
scripts in `tools/`, and permanent documentation in `docs/` belong in Git.
`_draft/` contains local manuscripts, research notes and QA records; `.gitignore`
excludes it along with editor backups, build output, caches and inspection contact
sheets. Keep these local files on disk; they are not included in new commits.
Previously committed QA files remain available in Git history.

Before a repository-wide commit, use `git add -A` and review
`git diff --cached --stat` and `git diff --cached`. Real article, asset and layout
changes remain visible and should be reviewed before pushing.

## Article images

Keep published figures in `assets/img/` and their generators in `tools/`.
Use `tools/figure_contact_sheet.py` for desktop and mobile inspection sheets.
It writes to `_draft/_checks/figures/<article>/`, outside the published site.
Chirpy generates the web app manifest from `_config.yml`. Keep only the icons
in `assets/img/favicons/`.

`bash tools/test.sh` builds the site and checks image references. To inspect
an existing build and save the grouped list, run

```sh
bundle exec ruby tools/check_blog_images.rb --site _site --report /tmp/blog-images.json
```

Missing linked images fail the check. The `review` list is advisory. Check
runtime paths, notebook outputs, generator inputs and alternate formats before
moving an unused file to `_draft/archive/<group>/`. Preserve its repository-relative
path so it can be restored. Git reports the old path as deleted for tracked files.

## Contributing

This repository is automatically updated with new releases from the theme repository. If you encounter any issues or want to contribute to its improvement, please visit the [theme repository][chirpy] to provide feedback.

## License

This work is published under [MIT][mit] License.

[gem]: https://rubygems.org/gems/jekyll-theme-chirpy
[chirpy]: https://github.com/cotes2020/jekyll-theme-chirpy/
[CD]: https://en.wikipedia.org/wiki/Continuous_deployment
[mit]: https://github.com/cotes2020/chirpy-starter/blob/master/LICENSE
