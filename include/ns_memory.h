#ifndef NS_MEMORY_H
#define NS_MEMORY_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
void *ns_alloc(size_t bytes);
void ns_free(void *ptr);
char *ns_strdup(const char *text);
#ifdef __cplusplus
}
#endif
#endif
