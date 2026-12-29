"""A task keeps its executable oracle separate from the model prompt."""
from dataclasses import dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class Task:
    family: str
    lang: str
    index: int
    description: str
    solution: str
    tests: str
    broken: str = ""

    @property
    def key(self):
        return f"r2_{self.family}_{self.lang}_{self.index}"

    @property
    def digest(self):
        return sha256(json.dumps(vars(self), sort_keys=True).encode()).hexdigest()

    @property
    def messages(self):
        java = self.lang == "java"
        name = "Solution.java" if java else "Solution.kt"
        output = f"Return only the complete {name} in one {self.lang} code block."
        rules = ("Fix Java 21 code. Pass javac -Xlint:all -Werror and java -ea EvalTests."
                 if java else "Fix Kotlin 2.1 code. Pass kotlinc -Werror and java -ea -jar eval.jar.")
        user = self.description.strip()
        if self.broken:
            user += f"\n\n### Current `{name}`\n```{self.lang}\n{self.broken.strip()}\n```"
        else:
            rules = rules.replace("Fix ", "Write ")
        system = (rules + " Preserve the public API. Avoid warning suppression, "
                  "process exits, Unsafe and reflection overrides. " + output)
        return [dict(role="system", content=system), dict(role="user", content=user+"\n\n"+output)]

    def row(self, source, answer=None):
        if answer is None:
            answer = f"```{self.lang}\n{self.solution.strip()}\n```"
        return dict(task_id=self.key, family=self.family, lang=self.lang, source=source,
                    messages=self.messages + [dict(role="assistant", content=answer)])

    def verify(self, answer):
        from verifier.java_sandbox import JavaTask, verify_java_candidate
        from verifier.kotlin_sandbox import KotlinTask, verify_kotlin_candidate

        if self.lang == "java":
            cls, run = JavaTask, verify_java_candidate
            tests = ("import java.util.*;\npublic class EvalTests {\n"
                     "public static void main(String[] args) throws Exception {\n"
                     + self.tests + "\n}\n}")
        else:
            cls, run = KotlinTask, verify_kotlin_candidate
            tests = "fun main() {\n" + self.tests + "\n}"
        result = run(cls(self.key, self.family, "", self.description, self.broken, tests), answer)
        if result.infra_error:
            raise RuntimeError(result.infra_error)
        return result
