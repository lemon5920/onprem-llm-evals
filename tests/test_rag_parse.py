from onprem_llm_evals.rag.chunk import FixedLengthChunker, chunk_document
from onprem_llm_evals.rag.parse import Heading, heading_path, parse

LODASH = """\
# <a href="https://lodash.com/">lodash</a> <span>v4.18.1</span>

<!-- div class="toc-container" -->

## `Array`
* <a href="#_chunkarray-size1">`_.chunk`</a>

<!-- div class="doc-container" -->

## `“Array” Methods`

<!-- div -->

<h3 id="_chunkarray-size1"><code>_.chunk(array, [size=1])</code></h3>
[&#x24C8;](https://github.com/lodash/lodash/blob/4.18.1/lodash.js#L6934 "View in source") [&#x24C9;][1]

Creates an array of elements split into groups the length of `size`.

#### Example
```js
_.chunk(['a', 'b', 'c', 'd'], 2);
// => [['a', 'b'], ['c', 'd']]
```
---

<!-- /div -->

 [1]: #array "Jump back to the TOC."
"""

MDX = """\
---
title: useState
---

import {Sandpack} from 'components';

<Intro>

`useState` lets you add a <CodeStep step={1}>state variable</CodeStep> to your component.

</Intro>

## Reference {/*reference*/}

### \\</> `setValue:` {#setvalue}

Render `<div>` here, not <Counter />.

<Admonition type="important" title="Rules">

Keep this.

</Admonition>

<Diagram
  name="tree"
  alt="A tree"
>

Caption text.

</Diagram>

| `isDirty` | Set after edits.<CodeArea withOutCopy rawData={`const {\\n  formState: { isDirty },\\n} = useForm();`}/> |
| `Form` | Wrap it.<CodeArea withOutCopy rawData="<Form control={control} />"/> |

<CodeArea
  rawData={`// read it first
const { isDirty } = formState;
return <button disabled={!isDirty} />;
`}
/>

<CodeArea rawData={formStateExample} url="https://example.com" />

<Sandpack>

```js
export default function App() {
  return <Counter />;
}
```

</Sandpack>
"""

HUGO = """\
---
title: Pods
content_type: concept
---

<!-- overview -->

A Pod runs {{< glossary_tooltip text="containers" term_id="container" >}} together
on a {{< glossary_tooltip term_id="node" >}}; see {{< api-reference page="core/pod-v1" >}}.

Write `{{</* note */>}}` to add a note.

{{< comment >}}
Hidden from readers.
{{< /comment >}}

## Limits {#limits}

{{< note >}}
Set limits.
{{< /note >}}

{{< feature-state for_k8s_version="v1.25" state="stable" >}}

{{< include "task-tutorial-prereqs.md" >}}

{{< glossary_definition term_id="pod" length="all" >}}

{{< highlight yaml >}}
kind: Pod
{{< /highlight >}}

* Track {{< highlight promql "hl_inline=true" >}}sum(workqueue_depth{name="a",
  job="b"}){{< /highlight >}} for backlogs.

<pre><span># one of local or external</span>
etcd:
  # external:
</pre>

```shell
curl -LO https://dl.k8s.io/v{{< skew currentVersion >}}/kubectl
```

## {{% heading "whatsnext" %}}

See [Pods]({{< ref "/docs/concepts/workloads/pods" >}}).
"""


def test_lodash_keeps_entries_and_code_and_drops_toc_and_icons():
    document = parse("lodash", "doc/README.md", LODASH, "lodash")

    assert document.doc_id == "lodash/doc/README.md"
    assert document.title == "lodash v4.18.1"
    assert [(h.level, h.title) for h in document.headings] == [
        (1, "lodash v4.18.1"),
        (2, "`“Array” Methods`"),
        (3, "_.chunk(array, [size=1])"),
        (4, "Example"),
    ]
    assert "```js\n_.chunk(['a', 'b', 'c', 'd'], 2);\n// => [['a', 'b'], ['c', 'd']]\n```" in document.text
    assert "View in source" not in document.text
    assert "## `Array`" not in document.text
    assert "Jump back" not in document.text
    assert document.dropped["lodash_toc"] == 1
    assert document.dropped["lodash_source_links"] == 1
    assert document.dropped["lodash_separator"] == 1


def test_mdx_drops_components_and_keeps_their_text_and_code():
    document = parse("react", "src/content/reference/react/useState.md", MDX, "mdx")

    assert document.title == "useState"
    assert document.text.startswith("# useState\n")
    assert "`useState` lets you add a state variable to your component." in document.text
    assert "## Reference\n" in document.text
    assert "### </> `setValue:`\n" in document.text
    assert "Render `<div>` here, not ." in document.text
    assert "Rules\n\nKeep this." in document.text
    assert "Caption text." in document.text
    assert "alt=" not in document.text
    assert "```js\nexport default function App() {\n  return <Counter />;\n}\n```" in document.text
    assert "import {Sandpack}" not in document.text
    assert "Set after edits. `const { formState: { isDirty }, } = useForm();`  |" in document.text
    assert "Wrap it. `<Form control={control} />`  |" in document.text
    assert (
        "```\n// read it first\nconst { isDirty } = formState;\n"
        "return <button disabled={!isDirty} />;\n```"
    ) in document.text
    assert "CodeArea" not in document.text and "formStateExample" not in document.text
    assert document.dropped["jsx:CodeArea"] == 4
    assert document.dropped["mdx_code_reference"] == 1
    assert "\n\n\n" not in document.text
    assert document.dropped["front_matter"] == 1
    assert document.dropped["mdx_import_export"] == 1
    assert document.dropped["mdx_comment"] == 1
    assert document.dropped["jsx:Sandpack"] == 2
    assert document.dropped["jsx:Diagram"] == 2
    assert document.dropped["jsx:CodeStep"] == 2


def test_hugo_renders_text_shortcodes_and_counts_dropped_ones():
    document = parse("kubernetes", "content/en/docs/concepts/pods.md", HUGO, "hugo")

    assert document.title == "Pods"
    assert "A Pod runs containers together\non a node; see core/pod-v1." in document.text
    assert "Write `{{< note >}}` to add a note." in document.text
    assert "Hidden from readers." not in document.text
    assert "## Limits\n\nNote:\nSet limits." in document.text
    assert document.dropped["heading_id"] == 1
    assert "FEATURE STATE: Kubernetes v1.25 [stable]" in document.text
    assert "```yaml\nkind: Pod\n```" in document.text
    assert '* Track `sum(workqueue_depth{name="a", job="b"})` for backlogs.' in document.text
    assert "# one of local or external\netcd:\n  # external:\n" in document.text
    assert "one of local or external" not in [h.title for h in document.headings]
    assert "external:" not in [h.title for h in document.headings]
    assert [h.title for h in document.headings][-1] == "What's next"
    assert "curl -LO https://dl.k8s.io/v/kubectl" in document.text
    assert "## What's next" in document.text
    assert "See [Pods](/docs/concepts/workloads/pods)." in document.text
    assert "overview" not in document.text
    assert document.dropped["shortcode:include"] == 1
    assert document.dropped["shortcode:glossary_definition"] == 1
    assert "\npod\n" not in document.text
    assert document.dropped["shortcode:skew"] == 1
    assert document.dropped["shortcode:comment"] == 1
    assert document.dropped["html_comment"] == 1


def test_heading_offsets_point_at_heading_lines():
    for fmt, source in (("lodash", LODASH), ("mdx", MDX), ("hugo", HUGO)):
        document = parse("c", "p.md", source, fmt)
        for heading in document.headings:
            line = document.text[heading.start:].split("\n", 1)[0]
            assert line == "#" * heading.level + " " + heading.title


def test_heading_path_is_the_hierarchy_in_effect():
    headings = (
        Heading(0, 1, "Title"),
        Heading(10, 2, "A"),
        Heading(20, 3, "A.1"),
        Heading(30, 2, "B"),
    )

    assert heading_path(headings, 0) == ("Title",)
    assert heading_path(headings, 25) == ("Title", "A", "A.1")
    assert heading_path(headings, 30) == ("Title", "B")


def test_every_chunk_is_its_documents_text_at_its_offsets():
    chunker = FixedLengthChunker(size=120, overlap=30)
    for fmt, source in (("lodash", LODASH), ("mdx", MDX), ("hugo", HUGO)):
        document = parse("c", "p.md", source, fmt)
        chunks = chunk_document(document, chunker)
        assert chunks
        for chunk in chunks:
            assert document.text[chunk.start:chunk.end] == chunk.text
            assert chunk.headings == heading_path(document.headings, chunk.start)
        assert chunks[0].start == 0
        assert chunks[-1].end == len(document.text)
        for before, after in zip(chunks, chunks[1:]):
            assert after.start == before.end - 30
        assert max(len(chunk.text) for chunk in chunks) <= 120
